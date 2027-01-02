"""I-037 D1. Privileged development diagnostics on four frozen E2 maps."""

import argparse
import json
import resource
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import linalg
from scipy.spatial.distance import cdist, pdist

from . import frozen_study as fs
from . import rdj1b as b
from . import reset_cpu as cpu
from .frozen_study import check

world = b.a.world
score = b.a.score
ROOT = b.a.ROOT / "docs/results/rd-j1-2027-01-01"
B_SHA = "93f5b9e612149dea6611cdcc2d16ace224d22f85b167b230e61694a516455916"
ARM = "e2.2.sparse"
KEYS = [f"{i}/{law}" for i in range(2) for law in ("rotation", "affine")]


def guard():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    if peak >= 2 * 1024**3:
        raise MemoryError("D1 2 GiB RSS ceiling")


def archived(z, key, audit):
    def get(name):
        return z[key + "/" + name]

    r = world.w.Renderer(get("q"), float(get("alpha").item()), 0.0)
    dev = tuple(get("dev_" + k) for k in "xay")
    fresh = tuple(get("fresh_" + k) for k in "xay")
    return world.Cell(
        r,
        get("rows"),
        dev,
        {"fresh/1": fresh},
        audit,
        get("gauge"),
        key.split("/")[1],
        get("frame"),
    )


def verify(c, a):
    check(
        fs.digest(c.rows) == a["calibration"] and fs.digest(*c.dev) == a["check"],
        "development inputs",
    )
    check(fs.digest(*c.panels["fresh/1"]) == a["split"]["fresh/1"], "parity inputs")
    check(
        fs.digest(c.frame, c.gauge, c.renderer.q, np.array([c.renderer.alpha])) == a["frame"],
        "frame",
    )


def load(args, report):
    path = args.stage_b
    check(path and fs.sha(path) == B_SHA, "Stage B receipt")
    receipt = json.loads(path.read_bytes())
    check(b.pins() == receipt["pins"], "J1 source or environment drift")
    apath = ROOT / "j1a.json"
    check(fs.sha(apath) == receipt["stage_a_sha256"], "Stage A receipt")
    a = b.stage_a(apath, False)
    manifest = a["manifest_sha256"]
    check(receipt["manifest_sha256"] == manifest and a["seed"] == 891846, "development manifest")
    check(fs.sha(b.sibling(path)) == receipt["sealed_sha256"], "Stage B payload")
    saved = b.verified_stage_b(path, receipt)
    v = saved["1024"]
    check(v["selected"][ARM] == 1, "selection")
    report.update(
        stage_b=B_SHA,
        stage_a=receipt["stage_a_sha256"],
        sealed=receipt["sealed_sha256"],
        manifest=manifest,
        development_seed=a["seed"],
    )
    if args.inputs:
        report["inputs_sha"] = fs.sha(args.inputs)
        with np.load(args.inputs, allow_pickle=False) as z:
            cells = {k: archived(z, k, saved["audit"][k]) for k in KEYS}
    else:
        check(args.replay, "exact replay must be explicit")
        cells, _ = b.replay(a["seed"], manifest)
    result = {}
    for k in KEYS:
        c = cells[k]
        verify(c, saved["audit"][k])
        row = v["trials"][k][ARM]["1"]
        spec, weights = b.program.unpack(b.score.checked(row))
        check(spec == ["e2", 2, "sparse", 1], "original map")
        ref = v["scores"][k][ARM + "/1"]["trials"]["panels"]["fresh/1"]["initial"]
        with torch.random.fork_rng(devices=[]):
            api = b.program.functions(spec, weights)
        result[k] = (c, api, weights, ref, row["sha256"])
    return result


def parity(c, api, m, ref):
    rows, unit = b.packets(c, 1024, False)
    norm = b.net.normalized(rows)
    check(all(np.array_equal(v, m[k]) for k, v in norm.items()), "normalizer")
    x = c.panels["fresh/1"][0]
    raw = c.renderer.render(x)
    encode, decode, _ = api
    z = encode(raw)
    pred = decode(z).astype(float)
    err, _ = score.distances(c.renderer, pred, x, unit)
    result = score.summary(err, 0.005)
    check(
        abs(result["p95"] - ref["p95"]) <= 1e-10
        and result["within"] == ref["within"]
        and result["covered"] == ref["covered"],
        "fresh/1 initial parity",
    )
    transported = decode(-np.roll(np.roll(-z, 1, axis=1), -1, axis=1))
    check(np.array_equal(transported, pred), "identity transport")
    mu, sd = m["mu"][:8], m["sd"][:8]

    def std(o):
        return (o.astype(np.float32) - mu) / sd

    restored = std(raw) * sd + mu
    check(np.max(abs(restored - raw)) < 1e-5, "unit round trip")
    return {
        "observation_unit": unit,
        "mu": m["mu"].tolist(),
        "sd": m["sd"].tolist(),
        "fresh": result,
        "archived_p95": ref["p95"],
        "identity_max": float(np.max(abs(transported - pred))),
        "restored_max": float(np.max(abs(restored - raw))),
        "raw_l2": cpu.summary(cpu.error(pred, raw, 1.0)),
        "standardized_l2": cpu.summary(cpu.error(std(pred), std(raw), 1.0)),
    }


def scaler(x):
    return x.mean(0), np.maximum(x.std(0), 1e-10)


def ridge(x, y, kind):
    xm, xs = scaler(x)
    ym, ys = scaler(y)
    z = (x - xm) / xs
    rhs = (y - ym) / ys
    width = None
    if kind == "gaussian":
        ds = pdist(z)
        width = float(np.median(ds[ds > 0])) if np.any(ds > 0) else 1.0

        def design(t):
            return np.exp(-cdist(t, z, "sqeuclidean") / (2 * width**2))

        gram = design(z)
    else:

        def design(t):
            return t

        gram = z.T @ z
        rhs = z.T @ rhs
    gram.flat[:: len(gram) + 1] += len(x) * 1e-6
    factor, lower = linalg.cho_factor(gram)
    rcond, info = linalg.lapack.dpocon(factor, float(linalg.norm(gram, 1)))
    check(info == 0 and rcond > 0, "conditioning")
    coef = linalg.cho_solve((factor, lower), rhs)
    return lambda v: design((v - xm) / xs) @ coef * ys + ym, {
        "cond1_estimate": 1.0 / rcond,
        "width": width,
    }


def collisions(x, target, future, unit, scale):
    x = x.astype(float)
    d = cdist(x, x) / scale
    np.fill_diagonal(d, np.inf)
    i, j = np.unravel_index(d.argmin(), d.shape)

    def audit(z):
        _, ids = np.unique(z, axis=0, return_inverse=True)
        a, b = np.where(np.triu(ids.ravel()[:, None] == ids.ravel()[None, :], 1))
        gap = cpu.error(future[a], future[b], unit)
        return {
            "equal_pairs": len(a),
            "conflicts": int((gap > 0.01).sum()),
            "max_future": float(gap.max(initial=0)),
        }

    return {
        "unit": scale,
        "fp64": audit(x),
        "fp32": audit(x.astype(np.float32)),
        "nearest": [int(i), int(j)],
        "distance": float(d[i, j]),
        "state_gap": float(np.linalg.norm(target[i] - target[j])),
        "future_gap": float(np.linalg.norm(future[i] - future[j]) / unit),
    }


def values(v):
    return [float(t) if np.isfinite(t) else None for t in v.ravel()]


def readout(p, t, o, r, unit, sunit):
    return {
        "state": cpu.summary(cpu.error(p[:, :2], t, sunit)),
        "rerender": cpu.summary(cpu.error(r.render(p[:, :2]), o, unit)),
        "direct": cpu.summary(cpu.error(p[:, 2:], o, unit)),
    }


def dynamics(u, v, a, x, ops, truth, render, unit, sunit):
    coef = world.affine_head(u, a, v)

    def advance(h, act):
        return h + world.fit.cross(h, act, 3) @ coef

    h = x.reshape(-1, 4, 2)[:, 0]
    free = []
    for op in ops.transpose(1, 0, 2):
        h = advance(h, op)
        free.append(h)
    pred = np.stack(free, 1).reshape(-1, 2)
    result = {}
    for key, p in [("restart", advance(x, ops.reshape(-1, 2))), ("free", pred)]:
        e = cpu.error(render(p), render(truth), unit)
        result[key] = {
            "state": cpu.summary(cpu.error(p, truth, sunit)),
            "rendered": cpu.summary(e),
            "d1": cpu.summary(e[::4]),
            "d4": cpu.summary(e[3::4], 0.01 if key == "free" else 0.005),
            "rows": values(e),
        }
    return result


def transport(api, obs, nxt, ops, unit, zunit, readers):
    encode, decode, step = api
    cur = encode(obs)
    target = encode(nxt)
    restart = step(cur, ops.reshape(-1, 2))
    h = cur[::4].copy()
    path = []
    for op in ops.transpose(1, 0, 2):
        h = step(h, op)
        path.append(h)
    free = np.stack(path, 1).reshape(target.shape)
    result = {}
    for name, d in {"native": decode, **readers}.items():
        t = d(target).astype(float)
        e = cpu.error(t, nxt, unit)
        result[name] = {"reencode": cpu.summary(e), "reencode_rows": values(e)}
        for mode, z in [("restart", restart), ("free", free)]:
            p = d(z).astype(float)
            cost = cpu.error(p, nxt, unit)
            gap = cpu.error(p, t, unit)
            diff = cost - e
            result[name][mode] = {
                "prediction": cpu.summary(cost),
                "d1": cpu.summary(cost[::4]),
                "d4": cpu.summary(cost[3::4], 0.01 if mode == "free" else 0.005),
                "decoded_gap": cpu.summary(gap),
                "rows": values(cost),
                "minus_reencode": values(diff),
                "gap_rows": values(gap),
            }
            if name != "native":
                baseline = np.array(result["native"][mode]["rows"], float)
                result[name][mode]["minus_native"] = values(cost - baseline)
        if name != "native":
            result[name]["minus_native"] = values(
                e - np.array(result["native"]["reencode_rows"], float)
            )
    for mode, z in [("restart", restart), ("free", free)]:
        gap = cpu.error(z.astype(float), target, zunit)
        result[mode + "_code_gap"] = {"summary": cpu.summary(gap), "rows": values(gap)}
    return result


def probe(c, api, unit):
    r = c.renderer
    encode, decode, _ = api
    flat = c.rows.reshape(-1, 18)
    raw, act, after = flat[:, :8], flat[:, 8:10], flat[:, 10:]
    state = r.inverse(raw)
    sunit = cpu.unit(state)
    start, ops, ends = c.dev
    pre = np.concatenate([start[:, None, :], ends[:, :-1]], axis=1).reshape(-1, 2)
    post = ends.reshape(-1, 2)
    obs, nxt = r.render(pre), r.render(post)
    native = decode(encode(obs)).astype(float)
    native_err = cpu.error(native, obs, unit)
    y = np.column_stack([state, raw])
    future = score.witness_future(c, pre, act[0])

    def views(o, t):
        return {"raw": o, "true": t, "E2": encode(o).astype(float), "folded": np.round(abs(t), 1)}

    training = views(raw, state)
    held = views(obs, pre)
    zunit = cpu.unit(training["E2"])
    result = {
        "state_unit": sunit,
        "code_unit": zunit,
        "native": cpu.summary(native_err),
        "native_rows": values(native_err),
        "views": {},
        "common_action": act[0].tolist(),
    }
    readers = {}
    dyn = result["actions"] = {
        "true": dynamics(state, r.inverse(after), act, pre, ops, post, r.render, unit, sunit)
    }
    for name, x in training.items():
        guard()
        u = held[name]
        entry = result["views"][name] = {
            "collisions": collisions(u, pre, future, unit, cpu.unit(x))
        }
        targets = y
        if name == "raw":
            targets = np.column_stack([y, np.roll(y, 4, axis=0)])
        for kind in ("affine", "gaussian"):
            f, stats = ridge(x, targets, kind)
            pred = f(u)
            out = entry[kind] = readout(pred[:, :10], pre, obs, r, unit, sunit)
            out.update(stats)
            if name == "raw":
                out["shuffled"] = readout(pred[:, 10:], pre, obs, r, unit, sunit)
            if name == "E2":
                readers[kind] = lambda z, reader=f: reader(z)[:, 2:]
                out["minus_native"] = values(cpu.error(pred[:, 2:], obs, unit) - native_err)
                dyn[kind] = dynamics(
                    f(x)[:, :2],
                    f(encode(after))[:, :2],
                    act,
                    pred[:, :2],
                    ops,
                    post,
                    r.render,
                    unit,
                    sunit,
                )
    raw_ctrl = result["views"]["raw"]
    result["controls_ok"] = raw_ctrl["affine"]["rerender"]["passed"] and all(
        not raw_ctrl[k]["shuffled"]["rerender"]["passed"] for k in readers
    )
    result["transport"] = transport(api, obs, nxt, ops, unit, zunit, readers)
    return result


def synthetic():
    # Deterministic open data, no development draw or archived program.
    r = world.w.Renderer(np.eye(8), 0.3, 0.0)

    def samples(n, offset):
        i = np.arange(offset, offset + n, dtype=float)
        x = np.column_stack([np.sin(2.31 * i), np.cos(0.517 * i)]) * 0.55
        j = np.arange(4)[None, :] + i[:, None] * 4
        a = 0.3 * np.stack([np.sin(j * 0.7), np.cos(j * 2.7)], axis=-1)
        return x, a, world.w.truth("affine", x, a, np.eye(2))

    x, a, y = samples(256, 0)
    pre = np.concatenate([x[:, None], y[:, :-1]], axis=1)
    rows = np.concatenate([r.render(pre), a, r.render(y)], axis=2)
    dev = samples(12, 300)
    fresh = samples(16, 400)
    c = world.Cell(
        r,
        rows,
        dev,
        {"fresh/1": (fresh[0], fresh[1][:, :1], fresh[2][:, :1])},
        {},
        np.eye(2),
        "affine",
        np.eye(2),
    )
    api = world.ceiling(c, rows.reshape(-1, 18), "exact")
    return {
        "synthetic": (
            c,
            api,
            b.net.normalized(rows.astype(np.float32)),
            {"p95": 0.0, "within": 16, "covered": 16},
            "synthetic",
        )
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage-b", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--inputs", type=Path)
    modes.add_argument("--replay", action="store_true")
    modes.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    check(args.smoke == (args.stage_b is None), "stage B required only for D1")
    args.out.touch(exist_ok=False)
    report = {
        "study": "I037-D1",
        "complete": False,
        "mode": "smoke" if args.smoke else "development",
        "input_mode": "synthetic" if args.smoke else "archive" if args.inputs else "exact_replay",
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "fresh_seed": None,
        "cells": {},
        "parity": {},
    }

    def work(r, save):
        tasks = synthetic() if args.smoke else load(args, r)
        guard()
        for key, (c, api, m, ref, sha) in tasks.items():
            r["parity"][key] = dict(program_sha=sha, **parity(c, api, m, ref))
        save()
        for key, (c, api, _, _, _) in tasks.items():
            r["cells"][key] = probe(c, api, r["parity"][key]["observation_unit"])
            guard()
            save()
        r["controls_ok"] = all(v["controls_ok"] for v in r["cells"].values())
        guard()
        return True

    return cpu.run(args.out, report, 900, [__file__, b.__file__, fs.__file__], work)


if __name__ == "__main__":
    raise SystemExit(main())
