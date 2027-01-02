"""I-042 open-fixture replay. No held draw or model selection."""

# isort: off
from . import reset_cpu as cpu
from . import reset_ladder as ladder
from . import reset_maps as maps
from .frozen_study import check, digest, sha

import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize
from torch.nn.utils import clip_grad_norm_, parameters_to_vector, vector_to_parameters

PIN = "78cc8b3d37d013470ad17f471036c42ae2c237883be44407b287ac840d07f952"
MODULES = [ladder.__file__, maps.__file__, cpu.fs.__file__]


def original(path):
    check(sha(path) == PIN, "I-042 receipt")
    r = json.loads(path.read_bytes())
    for name, pin in {
        **r["pins"],
        "reset_ladder.py": r["source_sha256"],
        "frozen_study.py": r["helper_sha256"],
    }.items():
        check(sha(Path(__file__).with_name(name)) == pin, "source drift")
    check(str(torch.__version__) == r["torch"] and np.__version__ == r["numpy"], "runtime drift")
    return r


def snapshot(model):
    return digest(*(p.detach().numpy() for p in model.parameters()))


def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64)


def api(model):
    def wrap(fn):
        @torch.no_grad()
        def run(*xs):
            return fn(*map(tensor, xs)).numpy()

        return run

    return wrap(model.encode), wrap(model.decode), wrap(model.step)


def adam(model, opt, x, a, n):
    for _ in range(n):
        opt.zero_grad(set_to_none=True)
        loss = maps.losses(model, x, a).sum()
        loss.backward()
        clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()


class Exhausted(Exception):
    pass


def polish(model, x, a, budget):
    # Scipy may exceed maxfun inside a line search. Install the last
    # accepted iterate only. Include line-search trials in the budget.
    calls = accepted = 0
    start = parameters_to_vector(model.parameters()).detach().numpy().copy()
    final = start.copy()

    def assign(v):
        vector_to_parameters(tensor(v.copy()), model.parameters())

    def evaluate(v):
        nonlocal calls
        if calls >= budget:
            raise Exhausted
        calls += 1
        assign(v)
        model.zero_grad(set_to_none=True)
        loss = maps.losses(model, x, a).sum()
        loss.backward()
        grad = torch.cat(
            [
                p.grad.flatten() if p.grad is not None else torch.zeros_like(p.flatten())
                for p in model.parameters()
            ]
        )
        check(torch.isfinite(grad).all() and torch.isfinite(loss), "nonfinite objective")
        return loss.item(), grad.detach().numpy()

    def callback(v):
        nonlocal final, accepted
        final = v.copy()
        accepted += 1

    try:
        r = minimize(
            evaluate,
            start,
            method="L-BFGS-B",
            jac=True,
            callback=callback,
            options={
                "maxiter": budget,
                "maxfun": budget,
                "maxcor": 20,
                "ftol": 1.0e-15,
                "gtol": 1.0e-11,
            },
        )
        reason = str(r.message)
        final = r.x
    except Exhausted:
        reason = "evaluation budget"
    assign(final)
    return {"calls": calls, "accepted": accepted, "reason": reason}


def measure(model, x, a, view, panels, unit):
    with torch.no_grad():
        parts = maps.losses(model, x, a).tolist()
    result = ladder.evaluate(api(model), view, panels, unit)
    result.update(state_sha256=snapshot(model), components=parts, common_objective=sum(parts))
    return result


def poly(z):
    x, y = z.T
    return np.column_stack([x**i * y ** (d - i) for d in range(6) for i in range(d + 1)])


def probe(h, z, labels, target, view, units):
    # Predecessors only. State and observation coefficients are separate columns.
    xunit, sunit = units
    mean = h.mean(0)
    scale = np.maximum(h.std(0), 1e-10)
    design = poly((h - mean) / scale)
    cond = float(np.linalg.cond(design))
    coef, _, rank, _ = np.linalg.lstsq(design, labels, rcond=1e-11)
    row = {"rank": int(rank), "condition": cond if np.isfinite(cond) else None}
    for name, p in [
        ("affine", cpu.linear(h, labels)(z)),
        ("kernel", cpu.rbf(h, labels)(z)),
        ("poly5", poly((z - mean) / scale) @ coef),
    ]:
        state = p[:, :2]
        row[name] = {
            "state": cpu.summary(cpu.error(state, target, sunit)),
            "rerender": cpu.summary(cpu.error(view.render(state), view.render(target), xunit)),
            "direct": cpu.summary(cpu.error(p[:, 2:], view.render(target), xunit)),
        }
    return row


def probes(view, panels, models):
    x, _, _, s = ladder.train_arrays(panels)
    starts = np.concatenate([v[0][:, 0] for k, v in panels.items() if k != "train"])
    labels = np.column_stack([s, x])
    units = cpu.unit(x), cpu.unit(s)
    mix = np.array([[0.6, 0.8], [-0.8, 0.6]]) @ np.diag([0.8, 1.3])
    cases = {
        "true": (s, starts),
        "gauge": (s @ mix, starts @ mix),
        "fold": (abs(s), abs(starts)),
        "shuffle": (s, starts),
    }
    for k, m in models.items():
        enc = api(m)[0]
        cases[k] = (enc(x), enc(view.render(starts)))
    result = {
        k: probe(
            h, z, np.roll(labels, 4, axis=0) if k == "shuffle" else labels, starts, view, units
        )
        for k, (h, z) in cases.items()
    }
    for kind in ("affine", "kernel", "poly5"):

        def ok(name, method=kind):
            return all(result[name][method][key]["passed"] for key in ("rerender", "direct"))

        result[kind + "_adequate"] = all(ok(n) for n in ("true", "gauge", "reference")) and not any(
            result[n][kind][key]["passed"]
            for n in ("fold", "shuffle")
            for key in ("rerender", "direct")
        )
    return result


def cell(key, seed, smoke, receipt):
    view, panels = ladder.prepared(key, seed, smoke)
    hashes = {k: digest(*v) for k, v in panels.items()}
    if receipt is not None:
        source = receipt["A"][key]
        check(
            source["panel_hashes"] == hashes and source["sensor_hash"] == digest(view.q),
            "fixture drift",
        )
    _, actions, obs = panels["train"]
    x, a = tensor(obs), tensor(actions)
    unit = cpu.unit(ladder.train_arrays(panels)[0])
    torch.manual_seed(seed)
    base = maps.Chart(x.shape[-1], a.shape[-1], "joint").double()
    opt = torch.optim.Adam(base.parameters(), lr=0.004)
    half = 2 if smoke else 400
    start = cpu.elapsed()
    adam(base, opt, x, a, half)
    branch = copy.deepcopy(base)
    common = cpu.elapsed() - start
    out = {
        "panel_hashes": hashes,
        "shared_sha": snapshot(branch),
        "shared_calls": half,
        "shared_seconds": common,
    }
    start = cpu.elapsed()
    adam(base, opt, x, a, half)
    out["adam"] = {"calls": half, "seconds": cpu.elapsed() - start}
    if receipt is not None:
        check(
            snapshot(base) == receipt["B"][key]["joint"]["meta"]["state_sha256"],
            "Adam replay drift",
        )
    start = cpu.elapsed()
    out["hybrid"] = polish(branch, x, a, half)
    out["hybrid"]["seconds"] = cpu.elapsed() - start
    ref = copy.deepcopy(base)
    ref.exact_chart(view, x, a)
    near = copy.deepcopy(ref)
    with torch.no_grad():
        for p in near.parameters():
            p.add_(0.01 * torch.sin(torch.arange(p.numel(), dtype=p.dtype).reshape_as(p) + 1))
        out["near_start"] = maps.losses(near, x, a).sum().item()
    start = cpu.elapsed()
    out["near"] = polish(near, x, a, 2 * half)
    out["near"]["seconds"] = cpu.elapsed() - start
    models = {"adam": base, "hybrid": branch, "reference": ref, "near": near}
    out["scores"] = {k: measure(m, x, a, view, panels, unit) for k, m in models.items()}
    check(out["scores"]["reference"]["pass"], "reference failed")
    scores = out["scores"]
    for row in scores.values():
        train = row["panels"]["train"]
        row["training_tails"] = all(
            train[k]["passed"] for k in ("all_initial", "restart", "endpoint")
        )
        row["possible_mismatch"] = (
            not row["training_tails"]
            and abs(row["common_objective"] - scores["reference"]["common_objective"]) <= 1e-10
        )
    out["practical_rescue"] = (
        scores["hybrid"]["training_tails"]
        and 10 * scores["hybrid"]["common_objective"] <= scores["adam"]["common_objective"]
    )
    out["probes"] = probes(view, panels, models)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--ladder", type=Path)
    args = parser.parse_args()
    prior = None if args.smoke else original(args.ladder)
    seed = cpu.SMOKE if args.smoke else prior["seed"]
    report = {
        "study": "reset-opt",
        "complete": False,
        "mode": "smoke" if args.smoke else "open_replay",
        "seed": seed,
        "receipt": None if args.smoke else PIN,
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "cells": {},
    }
    args.out.touch(exist_ok=False)

    def work(r, save):
        for k in ladder.B:
            r["cells"][k] = cell(k, seed, args.smoke, prior)
            save()
        return True

    return cpu.run(args.out, report, 900, [__file__, *MODULES], work)


if __name__ == "__main__":
    raise SystemExit(main())
