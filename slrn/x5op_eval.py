"""Evaluator only. Randomized observations, independent truth and paired gates."""

from time import perf_counter

import numpy as np
import torch

from . import frozen_study as fs
from . import orth_validation as val
from . import x5op_fit as fit

CELLS = {1: "d1", 2: "ab", 16: "d16", 64: "d64"}
VIEWS = ("SU2", "SO3")


def rng(seed, tag, index=0):
    return np.random.default_rng([seed, tag, index])


def rotations(r, n, d):
    q, t = np.linalg.qr(r.normal(size=(n, d, d)))
    q *= np.sign(np.diagonal(t, axis1=1, axis2=2))[:, None, :]
    q[:, :, -1] *= np.sign(np.linalg.det(q))[:, None]
    return q


def splits(seed, n):
    draw = lambda k, shape: val.draw(val.T2, rng(seed, k), shape)
    train, check, paths = draw(0, (256,)), draw(1, (64,)), draw(2, (n, 64))
    starts = val.starts(val.T2, rng(seed, 3), n)
    codes = [
        {row.tobytes() for row in a.astype("<f4").reshape(-1, 3)} for a in (train, check, paths)
    ]
    fs.check(sum(map(len, codes)) == len(set.union(*codes)), "action overlap")
    manifest = {
        k: fs.digest(a)
        for k, a in zip(
            ("fit", "check", "paths", "starts"), (train, check, paths, starts), strict=True
        )
    }
    return np.vstack((train, check)), starts, paths, manifest


def independent(starts, paths):
    truth = val.truth(val.T2, starts, paths)
    reverse = val.truth(val.T2, starts, paths[:, [1, 0]])
    for actions, expected in ((paths, truth), (paths[:, [1, 0]], reverse)):
        states = starts
        for i, z in enumerate(actions.swapaxes(0, 1), 1):
            states = (val.o.left_matrix(val.o.pre.lift_su2(z)) @ states[..., None])[..., 0]
            fs.check(np.max(np.abs(states - expected[i])) < 1e-10, "Hamilton order mismatch")
    return {**{k: truth[d] for d, k in CELLS.items()}, "ba": reverse[2]}


def masks(seed, index):
    random = rng(seed, 4, index)
    return rotations(random, 1, 3)[0], rotations(random, 1, 4)[0]


@torch.no_grad()
def observe(model, actions, frames, probes):
    action, state = frames
    raw = val.fp(probes.transpose(0, 2, 1).reshape(-1, 4))
    z = np.repeat(actions, 4, axis=0)
    then = perf_counter()
    y = model.step_state(raw, val.fp(z))
    query = perf_counter() - then
    then = perf_counter()
    _, native = val.o.gen(model, z)
    fs.check(torch.equal(y, val.mv(val.fp(native), raw)), "native probe replay")
    replay = perf_counter() - then
    then = perf_counter()
    observed = actions.astype(np.float32) @ action.T
    h = state @ raw.double().numpy().reshape(-1, 4, 4).transpose(0, 2, 1)
    target = state @ y.double().numpy().reshape(-1, 4, 4).transpose(0, 2, 1)
    return (observed, h, target), {
        "queries": len(y),
        "replay_steps": len(y),
        "query_s": query,
        "replay_s": replay,
        "mask_s": perf_counter() - then,
    }


@torch.no_grad()
def evaluate(model, program, frames, starts, paths):
    # A full call includes start encoding, input/output frame changes and final decoding.
    t = perf_counter()
    if program is not None:
        op = program.deploy()
        action, state = map(val.fp, frames)
    load = perf_counter() - t
    ys = {}
    valid = True
    for reverse in (False, True):
        then = perf_counter()
        h = model.encode_init(val.fp(starts))
        z = val.fp(paths[:, [1, 0]] if reverse else paths)
        if program is not None:
            h = h @ state.T
            z = z @ action.T
        saved = {}
        for d, u in enumerate(z.transpose(0, 1), 1):
            h = model.step_state(h, u) if program is None else val.mv(op(u), h)
            if d in CELLS:
                saved[d] = h

        def decode(x):
            return model.decode_state(x if program is None else x @ state).double().numpy()

        endpoint = decode(h)
        elapsed = perf_counter() - then
        if reverse:
            ys["ba"] = endpoint
            reverse_s = elapsed
        else:
            main_s = elapsed
            ys.update({key: decode(saved[d]) if d != 64 else endpoint for d, key in CELLS.items()})
        valid &= all(np.isfinite(v).all() for v in ys.values())
    return ys, {
        "load_s": load,
        "call_s": main_s,
        "reverse_s": reverse_s,
        "steps": len(paths) * 66,
        "finite": valid,
    }


def metrics(pred, native, truth):
    results = {}
    for k, target in truth.items():
        y = pred[k]
        finite = np.isfinite(y).all(axis=1)
        if not finite.all() or not np.isfinite(native[k]).all():
            results[k] = {"passed": False, "finite": int(finite.sum())}
            continue

        def score(a, b):
            return {
                view: {m: float(v[m]) for m in ("p95_deg", "max_deg", "zero_vec_rate")}
                for view, v in val.o.pre.score_su2_so3(a, b).items()
            }

        t = score(target, y)
        n = score(target, native[k])
        gap = score(native[k], y)
        ok = all(
            t[v]["zero_vec_rate"] == gap[v]["zero_vec_rate"] == 0
            and t[v]["p95_deg"] <= min(10, n[v]["p95_deg"] + 0.1)
            and gap[v]["p95_deg"] <= 0.1
            for v in VIEWS
        )
        results[k] = {"truth": t, "gap": gap, "passed": ok, "finite": int(finite.sum())}
    return {"cells": results, "passed": all(r["passed"] for r in results.values())}


def verify(packet, model, frames, programs, starts, paths, truth):
    scores = {}
    packet["scores"] = scores
    seen = {}
    for name in ("native", *fit.ARMS):
        start = perf_counter()
        if name != "native" and name not in programs:
            scores[name] = {"passed": False, "abstained": True}
            continue
        program = programs.get(name)
        digest = program.info()["sha256"] if program else "native"
        if digest in seen:
            source = seen[digest]
            row = {**scores[source], "reused": source}
        else:
            pred, stats = evaluate(model, program, frames, starts, paths)
            if name == "native":
                native = pred
            row = {
                **metrics(pred, native, truth),
                **stats,
                "sha256": digest,
                "verify_s": perf_counter() - start,
            }
            seen[digest] = name
        build = 0.0 if name == "native" else packet["fits"][name]["seconds"] + row["load_s"]
        row.update(build_s=build, totals_s={n: build + n * row["call_s"] for n in (1, 100, 10000)})
        scores[name] = row


def decision(packets, smoke):
    fs.check(len(packets) == (1 if smoke else 8), "incomplete denominator")
    passed = {
        name: sum(p["scores"][name]["passed"] for p in packets) for name in ("native", *fit.ARMS)
    }
    winners = [name for name in fit.CLASSICAL if passed[name] == len(packets)]
    cap = any(f["cap_hit"] for p in packets for f in p["fits"].values())
    invalid = any(
        "refusal" in p["diagnostics"]
        or p["fits"]["adapt"].get("invalid")
        or any(not s.get("finite", True) for s in p["scores"].values())
        for p in packets
    )
    separation = {}
    for name in ("frozen", "regression"):
        rows = [p["scores"][name].get("cells", {}) for p in packets]
        separation[name] = {
            "d1": sum(r.get("d1", {}).get("passed", False) for r in rows),
            "deep_misses": sum(
                r.get("d64", {}).get("gap", {}).get("SU2", {}).get("p95_deg", 0) > 0.2 for r in rows
            ),
        }
    status = "UNRESOLVED"
    if cap:
        status = "UNFINISHED_CAP"
    elif invalid or passed["native"] != len(packets):
        status = "UNRESOLVED_INVALID_OR_NATIVE"
    elif smoke:
        status = "SMOKE_ONLY"
    elif winners:
        status = "CLASSICAL_MATCH"
    elif passed["adapt"] == 8 and all(
        v["d1"] == 8 and v["deep_misses"] >= 7 for v in separation.values()
    ):
        status = "ADAPTATION_SEPARATES"
    return {
        "status": status,
        "passed": passed,
        "classical_all": winners,
        "primary": separation,
        "unfinished": cap,
        "promotion": False,
    }


def fixtures(seed):
    r = rng(seed, 100)
    z = r.normal(0, 0.35, (320, 3))
    h = rotations(r, 320, 4)
    initial = r.normal(0, 0.5, (4, 64))
    gen = r.normal(0, 0.08, (3, 6))

    def linear(x):
        a = np.zeros((len(x), 4, 4))
        a[:, fit.UPPER[0], fit.UPPER[1]] = x @ gen
        return fit.expm(a - a.transpose(0, 2, 1))

    held = r.normal(0, 0.35, (32, 3))
    fixed = np.eye(4)
    c, s = np.cos(np.pi / 180), np.sin(np.pi / 180)
    fixed[:2, :2] = [[c, -s], [s, c]]
    deficient = h.copy()
    deficient[:, 2:] = 0
    twin = np.diag([1.0, 1.0, -1.0, -1.0])
    fs.check(np.array_equal(twin @ deficient, deficient), "ambiguous fixture")
    cases = {
        "linear": (h, linear(z) @ h),
        "constant": (h, fixed @ h),
        "ambiguous": (deficient, deficient),
        "random": (h, rotations(r, 320, 4) @ h),
        "cut": (h, twin @ h),
    }
    results = {}
    for kind, (x, y) in cases.items():
        report, models = fit.submit(z, x, y, initial)
        fs.check(not any(f["cap_hit"] for f in report["fits"].values()), "fixture cap")
        result = {"submitted": list(models), "diagnostics": report["diagnostics"]}
        results[kind] = result
        if kind in ("ambiguous", "random"):
            fs.check(not models, "false certificate")
        elif kind == "cut":
            fs.check(
                set(models) == {"matrix"} and report["diagnostics"]["refusal"] == "cut",
                "log branch",
            )
        else:
            require = fit.ARMS if kind == "constant" else ("linear",)
            errors = {}
            for name in require:
                fs.check(name in models, "missing positive " + name)
                q = models[name].deploy()(val.fp(held)).double().numpy()
                expected = fixed if kind == "constant" else linear(held)
                errors[name] = float(np.linalg.norm(q - expected, axis=(1, 2)).max())
                fs.check(errors[name] <= 1e-6, "positive operator error")
                if kind == "constant":
                    start = np.array([[1.0, 0.0, 0.0, 0.0]])
                    native = start @ np.linalg.matrix_power(fixed, 16).T
                    pred = start @ np.linalg.matrix_power(q[0], 16).T
                    row = metrics({"d16": pred}, {"d16": native}, {"d16": start})["cells"]["d16"]
                    fs.check(
                        not row["passed"]
                        and row["gap"]["SU2"]["p95_deg"] <= 0.1
                        and row["truth"]["SU2"]["p95_deg"] > 10,
                        "biased copy",
                    )
            result["max_error"] = errors
    return results
