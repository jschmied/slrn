"""Reconstruct I-045 blind fits. Stop before comparisons on any input or weight drift."""

# isort: off
from . import reset_cpu as cpu
from . import reset_ladder as ladder
from . import reset_opt as opt
from .frozen_study import check, digest, sha

import argparse
import copy
import json
from pathlib import Path
import numpy as np
import scipy
import torch

OPT_PIN = "be7d004f959cce51139935d04bd8a3a02d9813f10754d529923a0bd1765886d2"


def receipts(ladder_path, opt_path):
    base = opt.original(ladder_path)
    check(sha(opt_path) == OPT_PIN, "I-045 receipt")
    prior = json.loads(opt_path.read_bytes())
    check(prior["receipt"] == opt.PIN and prior["seed"] == base["seed"] == 891871, "open replay")
    check(
        prior["scipy"] == scipy.__version__
        and prior["torch"] == str(torch.__version__)
        and prior["numpy"] == np.__version__,
        "optimizer environment",
    )
    for name, pin in prior["pins"].items():
        check(sha(Path(__file__).with_name(name)) == pin, "optimizer source")
    return base, prior


def replay(key, seed, archives):
    smoke = archives is None
    view, panels = ladder.prepared(key, seed, smoke)
    hashes = {k: digest(*v) for k, v in panels.items()}
    if not smoke:
        base, prior = archives
        original = base["A"][key]
        saved = prior["cells"][key]
        check(
            original["sensor_hash"] == digest(view.q)
            and hashes == original["panel_hashes"] == saved["panel_hashes"],
            "input drift",
        )
        check(saved["probes"]["poly5_adequate"], "reader failed control")
    _, actions, obs = panels["train"]
    x, a = opt.tensor(obs), opt.tensor(actions)
    torch.manual_seed(seed)
    adam = opt.maps.Chart(x.shape[-1], a.shape[-1], "joint").double()
    optimizer = torch.optim.Adam(adam.parameters(), lr=0.004)
    half = 2 if smoke else 400
    opt.adam(adam, optimizer, x, a, half)
    hybrid = copy.deepcopy(adam)
    shared = opt.snapshot(hybrid)
    if not smoke:
        check(shared == saved["shared_sha"], "prefix drift")
    opt.adam(adam, optimizer, x, a, half)
    exit_info = opt.polish(hybrid, x, a, half)
    unit = cpu.unit(ladder.train_arrays(panels)[0])
    models = {"adam": adam, "hybrid": hybrid}
    native = {}
    for name, m in models.items():
        m.eval().requires_grad_(False)
        native[name] = opt.measure(m, x, a, view, panels, unit)
        if not smoke:
            expected = saved["scores"][name]
            check(
                all(value == expected[k] for k, value in native[name].items()),
                f"{name} parameter or baseline drift",
            )
    if not smoke:
        check(
            native["adam"]["state_sha256"] == base["B"][key]["joint"]["meta"]["state_sha256"],
            "Adam pin",
        )
        check(
            all(exit_info[k] == saved["hybrid"][k] for k in ("calls", "accepted", "reason")),
            "optimizer exit",
        )
    return (
        view,
        panels,
        models,
        unit,
        {
            "native": native,
            "shared_sha": shared,
            "optimizer": exit_info,
            "panel_hashes": hashes,
            "observation_unit": unit,
        },
    )


def reader(enc, x):
    # Only training predecessor observations reach the fit.
    h = enc(x)
    mean = h.mean(0)
    scale = np.maximum(1e-10, h.std(0))

    def features(z):
        return opt.poly((z - mean) / scale)

    design = features(h)
    coef, _, rank, _ = np.linalg.lstsq(design, x, rcond=1e-11)
    check(rank == 21, "polynomial rank")
    return lambda z: features(z) @ coef, {
        "reader_sha": digest(mean, scale, coef),
        "condition": float(np.linalg.cond(design)),
        "rank": int(rank),
    }


def verify_direct(dec, enc, view, panels, unit, expected):
    starts = np.concatenate([s[:, 0] for k, (s, _, _) in panels.items() if k != "train"])
    x = view.render(starts)
    stats = cpu.summary(cpu.error(dec(enc(x)), x, unit))
    if expected is not None:
        for k in ("n", "covered", "within", "passed"):
            check(stats[k] == expected[k], "direct counts")
        for k in ("median", "p95", "worst"):
            check(abs(stats[k] - expected[k]) < 1e-9, "direct quantile")
    return stats


def trajectory(enc, step, o, a):
    h = enc(o[:, 0])
    trace = [h]
    for op in a.transpose(1, 0, 2):
        h = step(h, op)
        check(np.isfinite(h).all() and np.max(abs(h)) < 1e10, "native trajectory invalid")
        trace.append(h)
    return np.stack(trace, 1)


def paired(old, new, tolerance):
    check(np.isfinite(old).all() and np.isfinite(new).all(), "nonfinite pair")
    delta = new - old
    return {
        "n": len(delta),
        "improved": int((delta < 0).sum()),
        "rescued": int(((old > tolerance) & (new <= tolerance)).sum()),
        "lost": int(((old <= tolerance) & (new > tolerance)).sum()),
        "median_change": float(np.median(delta)),
        "mean_change": float(np.mean(delta)),
        "delta": delta.tolist(),
    }


def run(source, study, keys, analyze):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--ladder", type=Path)
    parser.add_argument("--opt", type=Path)
    args = parser.parse_args()
    check(args.smoke == (args.opt is None), "supply both formal receipts together")
    archives = None if args.smoke else receipts(args.ladder, args.opt)
    seed = cpu.SMOKE if args.smoke else archives[0]["seed"]
    report = {
        "study": study,
        "complete": False,
        "mode": "smoke" if args.smoke else "open_replay",
        "seed": seed,
        "inputs": [] if args.smoke else [opt.PIN, OPT_PIN],
        "cells": {},
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    args.out.touch(exist_ok=False)

    def work(r, save):
        for key in keys:
            start = cpu.elapsed()
            view, panels, models, unit, cell = replay(key, seed, archives)
            cell["replay_s"] = cpu.elapsed() - start
            r["cells"][key] = cell
            save()
            x = ladder.train_arrays(panels)[0]
            for name, m in models.items():
                enc, dec, step = opt.api(m)
                poly, meta = reader(enc, x)
                expected = (
                    None
                    if args.smoke
                    else archives[1]["cells"][key]["probes"][name]["poly5"]["direct"]
                )
                meta["direct"] = verify_direct(poly, enc, view, panels, unit, expected)
                cell[name] = dict(
                    **meta,
                    **analyze(view, panels, unit, (enc, dec, step), poly, cell["native"][name]),
                )
                check(opt.snapshot(m) == cell["native"][name]["state_sha256"], "mutated fit")
            cell["total_s"] = cpu.elapsed() - start
            save()
        return True

    return cpu.run(args.out, report, 900, [source, __file__, opt.__file__, *opt.MODULES], work)
