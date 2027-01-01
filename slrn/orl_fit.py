"""ORL-1 four-fold selection and locked refit. Never called on sealed data."""

from time import process_time as cpu

import numpy as np
import torch

from . import frozen_study as fs
from . import orl_learn as learn
from . import orl_passive as passive
from . import orl_queries as query
from . import orl_score as score
from . import orl_world as world
from .orl_data import PRIMARY, direct


def state(arm, model):
    if arm == "kernel":
        return dict(zip(("centers", "coef", "gamma"), model, strict=True))
    return {k: v.detach().numpy() for k, v in model.state_dict().items()}


def freeze(path, arm, model):
    arrays = state(arm, model)
    np.savez(path, **arrays)
    with np.load(path, allow_pickle=False) as z:
        fs.check(all(np.array_equal(z[k], v) for k, v in arrays.items()), "serialization")
        if arm == "kernel":
            frozen = tuple(z[k] for k in arrays)
        else:
            frozen = learn.Learner(arm)
            frozen.load_state_dict({k: torch.from_numpy(z[k]) for k in arrays})
            frozen.eval().requires_grad_(False)
    return frozen, {
        "sha256": fs.sha(path),
        "stored": path.stat().st_size,
        "raw": sum(a.nbytes for a in arrays.values()),
    }


def rank(row):
    counts = row["counts"]
    worst = min(
        (hit / n if n else 0) / (0.95, 0.90)[j]
        for bands in counts.values()
        for j, (hit, n) in enumerate(bands)
    )
    correct = sum(hit for bands in counts.values() for hit, n in bands)
    return (row["false"], -worst, -correct, row["cpu"], row["bytes"], row["grid"], row["cut"])


def validate(samples, arm, grid, model, elapsed, raw, results):
    private = 0.0
    size = sum(v.nbytes for v in state(arm, model).values())
    for s in samples:
        if s.tag != PRIMARY or s.case in score.DIAGNOSTIC:
            continue
        for label, (packet, q, back) in zip(score.LABELS, s.calls, strict=True):
            t = cpu()
            prob = learn.distribution(arm, model, packet) if direct(packet) is not None else None
            spent = cpu() - t
            for cut in learn.THRESH:
                key = arm, grid, cut
                if key not in results:
                    results[key] = {
                        "arm": arm,
                        "grid": grid,
                        "cut": cut,
                        "counts": {k: [[0, 0], [0, 0]] for k in "EGT"},
                        "cpu": 0.0,
                        "bytes": size,
                        "false": 0,
                    }
                r = results[key]
                start = cpu()
                rule = learn.decode(prob, cut) if prob is not None else passive.blank()
                pred = query.predict(rule, q, back)
                r["cpu"] += spent + cpu() - start
                timer = cpu()
                raw(
                    [
                        [s.block, s.case, label, arm, grid, cut],
                        rule.tobytes().hex(),
                        None if prob is None else prob.max(-1).ravel().tolist(),
                        pred[0].tolist(),
                        pred[2].tolist(),
                    ]
                )
                grading = score.assess(s, pred)
                r["false"] += grading["veto"]
                for pair, stats in zip(r["counts"][packet.family], grading["bands"]):
                    pair[0] += stats["correct"]
                    pair[1] += stats["identified"]
                private += cpu() - timer
    for cut in learn.THRESH:
        results[arm, grid, cut]["cpu"] += elapsed
    return private


def fit(dev, root, smoke, folder, report, raw, checkpoint):
    t = cpu()
    packets = [s.calls[0][0] for block in dev for s in block if s.clean]
    data = learn.trainset(packets, [root, 166, 0, 9])
    n = len(data[0]) // 4
    fs.check(n == 3456, "augmentation count")
    report.update(
        augmented=4 * n,
        training_sha256=fs.digest(*(a.numpy() for a in data)),
        attempts=[],
        frozen={},
        fit_cpu={},
        augmentation_cpu=cpu() - t,
    )
    fit_cpu = report["fit_cpu"]
    for arm in learn.ARMS:
        fit_cpu[arm] = report["augmentation_cpu"]
    results = {}
    models = {}
    for fold in range(5):
        t = cpu()
        pool = (
            data
            if fold == 4
            else tuple(torch.cat([x[: fold * n], x[(fold + 1) * n :]]) for x in data)
        )
        shared = cpu() - t
        seed = int(world.rng(root, 0, fold, 10).integers(1 << 31))
        for arm in learn.ARMS:
            fit_cpu[arm] += shared
            grids = range(4) if fold < 4 else [report["selection"][arm]["grid"]]
            cache = None
            for grid in grids:
                row = {
                    "arm": arm,
                    "grid": grid,
                    "fold": fold,
                    "seed": seed,
                    "examples": len(pool[0]),
                    "complete": False,
                }
                report["attempts"].append(row)
                checkpoint()
                t = cpu()
                if arm == "kernel":
                    if cache is None:
                        cache = learn.kernels(pool)
                        kernel_time = cpu() - t
                    model = cache[grid]
                    row.update(
                        shared_grid_cpu=kernel_time, centers=len(model[0]), gamma=float(model[2])
                    )
                    elapsed = kernel_time
                else:
                    model, log = learn.train(arm, grid, pool, seed, smoke)
                    elapsed = cpu() - t
                    row.update(log)
                private = 0.0
                if fold < 4:
                    private = validate(dev[fold], arm, grid, model, elapsed, raw, results)
                else:
                    obj, pin = freeze(folder / (arm + ".npz"), arm, model)
                    report["frozen"][arm] = pin
                    models[arm] = (obj, report["selection"][arm]["cut"])
                row.update(complete=True, cpu=cpu() - t)
                row["private_validation_cpu"] = private
                fit_cpu[arm] += row["cpu"] - private
                checkpoint()
        if fold == 3:
            report["validation"] = list(results.values())
            chosen = {
                m: min((r for r in results.values() if r["arm"] == m), key=rank) for m in learn.ARMS
            }
            neural = min(("hae", "gru"), key=lambda k: rank(chosen[k]))
            report.update(
                selection=chosen,
                neural=neural,
                nominee=min((neural, "kernel"), key=lambda k: rank(chosen[k])),
            )
            checkpoint()
    return models
