"""Final D6 replay. Compare action prediction in the I-049 chart under a shared reader."""

# isort: off
from . import reset_replay as rr
from . import reset_square_metric as metric
import argparse
import json
from pathlib import Path
import numpy as np

cpu, ladder, check = rr.cpu, rr.ladder, rr.check
METRIC_PIN = "8cce2bf95061f46dfe793935870643568b7d2f37ec9a7e48a438bdc63d205110"


def archive(path):
    check(rr.sha(path) == METRIC_PIN, "I-049 receipt")
    data = json.loads(path.read_bytes())
    check(
        data["study"] == "square-metric"
        and data["mode"] == "open_replay"
        and data["complete"]
        and data["outcome"] == "DIAGNOSTIC"
        and data["inputs"] == [rr.opt.PIN, rr.OPT_PIN]
        and data["seed"] == 891871,
        "I-049 contract",
    )
    for name, pin in data["pins"].items():
        check(rr.sha(Path(__file__).with_name(name)) == pin, "I-049 source drift")
    return data["cells"]


def norm(z):
    return np.linalg.norm(z, axis=1)


def valid(z):
    size = norm(z)
    return np.isfinite(size) & (size > 1e-12)


def bilinear(z, actions, target):
    design = ladder.cross(z, actions)
    coef, _, rank, s = np.linalg.lstsq(design, target, rcond=1e-11)
    check(rank == design.shape[1], "deficient action design")

    def step(h, u):
        return ladder.cross(h, u) @ coef

    residual = norm(step(z, actions) - target)
    return step, {
        "rank": int(rank),
        "condition": float(s[0] / s[-1]),
        "sha": rr.digest(coef),
        "rms": float(np.sqrt(np.mean(residual**2))),
        "max": float(residual.max()),
        "coefficients": coef.tolist(),
    }


def projected(enc, poly, step, chart, read, anchor):
    check(anchor in ("none", "observed", "decoded"), "anchor")

    def initial(x):
        h = enc(x)
        if anchor == "none":
            return h
        return np.column_stack((h, norm(chart(x if anchor == "observed" else poly(h)))))

    def advance(h, a):
        if anchor == "none":
            return step(h, a)
        return np.column_stack((step(h[:, :-1], a), h[:, -1]))

    def coordinates(h):
        if anchor == "none":
            return chart(poly(h))
        z = chart(poly(h[:, :-1]))
        return z * (h[:, -1] / np.where(valid(z), norm(z), np.nan))[:, None]

    return (initial, lambda h: read(coordinates(h)), advance), coordinates


def prepare(obs, actions, api):
    # No panels, reference states, sensor, prior scores or simulator enter these solves.
    x, y = ladder.flat(obs[:, :-1]), ladder.flat(obs[:, 1:])
    a = ladder.flat(actions)
    identification, forms = metric.identify(obs)
    factor = forms["restricted"].copy()
    factor.setflags(write=False)

    def chart(o):
        return o @ factor

    enc, _, step = api
    poly, old = rr.reader(enc, x)
    reader, meta = rr.reader(chart, x)

    def read(z):
        return np.where(valid(z)[:, None], reader(z), np.nan)

    z, target = chart(x), chart(y)
    direct, fit = bilinear(z, a, target)
    shifted, neg = bilinear(z, np.roll(a, 1, axis=0), target)
    models = {
        "plain": (enc, poly, step),
        "restricted": metric.anchored(enc, poly, step, factor),
        "direct": (chart, read, direct),
        "shifted": (chart, read, shifted),
    }
    coords = {"direct": lambda h: h, "shifted": lambda h: h}
    for name, anchor in [("projected", "none"), ("observed", "observed"), ("decoded", "decoded")]:
        models[name], coords[name] = projected(enc, poly, step, chart, read, anchor)
    return (
        models,
        coords,
        {
            "identification": identification,
            "hybrid_reader": old,
            "shared_reader": meta,
            "action_fit": fit,
            "shifted_fit": neg,
            "reader_train": cpu.summary(cpu.error(read(z), x, cpu.unit(x))),
        },
    )


def check_factor(stats, previous):
    check(
        stats["independent_half"]
        and stats["pairs"] == 256
        and stats["pair_sha"] == previous["pair_sha"],
        "I-049 observation pairs",
    )
    for k in ("ambient_nullity", "zero_forms", "observable_dimension"):
        check(stats[k] == previous[k], "I-049 support")
    b, c = (np.array(q["factor"]) for q in (stats, previous))
    drift = float(np.linalg.norm(b @ b.T - c @ c.T) / np.linalg.norm(c @ c.T))
    check(drift < 1e-4, "I-049 form drift")
    return drift


def describe(e):
    s = cpu.summary(e)
    return {k: s[k] for k in ("n", "covered", "median", "p95", "worst")}


def geometry(pred, target):
    ok = valid(pred) & valid(target)
    r, s = norm(pred), norm(target)
    direction = norm(pred[ok] / r[ok, None] - target[ok] / s[ok, None])
    distance = np.full(len(r), np.nan)
    distance[ok] = direction
    return {
        "radial": describe(np.where(ok, abs(r - s), np.nan)),
        "direction": describe(distance),
        "distance": describe(np.where(ok, norm(pred - target), np.nan)),
    }


def pair(before, after, tol):
    # Invalid predictions are misses. Only compare magnitudes on finite pairs.
    both = np.isfinite(before) & np.isfinite(after)
    a = np.isfinite(before) & (before <= tol)
    b = np.isfinite(after) & (after <= tol)
    return {
        "n": len(a),
        "finite_pairs": int(both.sum()),
        "improved": int(((after < before) & both).sum()),
        "rescued": int((b & ~a).sum()),
        "lost": int((a & ~b).sum()),
    }


def finish(model, start, ops):
    enc, read, step = model
    h = enc(start)
    ok = np.isfinite(read(h)).all(1)
    for a in ops.transpose(1, 0, 2):
        new = step(h, a)
        ok &= np.isfinite(new).all(1) & (abs(new) < 1e10).all(1)
        h = np.where(ok[:, None], new, 0.0)
    h[~ok] = np.nan
    return h


def compare(models, coords, start, ops, y, unit, tol):
    chart, read, _ = models["direct"]
    target = chart(y)
    fresh = cpu.summary(cpu.error(read(target), y, unit))
    errors = {}
    geom = {}
    for name, model in models.items():
        h = finish(model, start, ops)
        errors[name] = cpu.error(model[1](h), y, unit)
        if name in coords:
            geom[name] = geometry(coords[name](h), target)
    scores = {name: cpu.summary(e, tol) for name, e in errors.items()}
    paired = {}
    for left, right in [
        ("plain", "restricted"),
        ("plain", "projected"),
        ("restricted", "decoded"),
        ("projected", "observed"),
        ("decoded", "observed"),
        ("observed", "direct"),
        ("projected", "direct"),
    ]:
        paired[left + "_to_" + right] = pair(errors[left], errors[right], tol)
    return {
        "fresh": fresh,
        "scores": scores,
        "geometry": geom,
        "paired": paired,
        "errors": {
            name: [float(v) if np.isfinite(v) else None for v in e] for name, e in errors.items()
        },
    }


def analyze(view, panels, unit, api, seed, previous=None):
    _, actions, obs = panels["train"]
    models, coords, record = prepare(obs, actions, api)
    if previous is not None:
        record["matrix_relative"] = check_factor(
            record["identification"], previous["identification"]
        )
        check(record["hybrid_reader"]["reader_sha"] == previous["reader_sha"], "reader drift")
        prior = previous["variants"]["poly5"]
    # The privileged controls run only after all scored models are frozen.
    controls = ladder.checks(view, panels, seed)
    record["oracle"] = controls["oracle_fit"]
    scores = {name: ladder.evaluate(model, view, panels, unit) for name, model in models.items()}
    check(not scores["shifted"]["pass"], "shifted action control")
    if previous is not None:
        for name in ("plain", "restricted"):
            check(scores[name] == prior["scores"][name], "I-049 rollout drift")
    rows = {}
    for key, (_, a, o) in panels.items():
        row = rows[key] = {}
        for mode, depth, tol in [
            ("restart", 1, 0.005),
            ("endpoint", a.shape[1], ladder.DEPTH.get(a.shape[1], 0.01)),
        ]:
            w = compare(models, coords, o[:, -depth - 1], a[:, -depth:], o[:, -1], unit, tol)
            row[mode] = w
            if mode == "endpoint":
                for name, v in w["scores"].items():
                    check(v == scores[name]["panels"][key]["endpoint"], "endpoint parity")
            if previous is not None:
                b = prior["comparisons"][key][mode]
                check(
                    w["scores"]["plain"] == b["plain"]
                    and w["scores"]["restricted"] == b["restricted"]["score"],
                    "I-049 paired baseline drift",
                )
        if a.shape[1] == 1:
            check(row["restart"] == row["endpoint"], "one-step parity")
    ev = [row["restart"] for k, row in rows.items() if k not in ("train", "val")]
    passes = {name: sum(w["scores"][name]["passed"] for w in ev) for name in models}
    return dict(
        **record,
        scores=scores,
        comparisons=rows,
        evaluation_panels=len(ev),
        fresh_passes=sum(w["fresh"]["passed"] for w in ev),
        local_passes=passes,
        direct_local=passes["direct"] == len(ev),
        direct_full=scores["direct"]["pass"],
    )


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--ladder", type=Path)
    parser.add_argument("--opt", type=Path)
    parser.add_argument("--metric", type=Path)
    args = parser.parse_args()
    check(
        args.smoke == (args.opt is None) == (args.metric is None),
        "supply all three receipts together",
    )
    archives = None if args.smoke else rr.receipts(args.ladder, args.opt)
    previous = None if args.smoke else archive(args.metric)
    seed = cpu.SMOKE if args.smoke else archives[0]["seed"]
    report = {
        "study": "square-coordinates",
        "mode": "smoke" if args.smoke else "open_replay",
        "seed": seed,
        "inputs": [] if args.smoke else [rr.opt.PIN, rr.OPT_PIN, METRIC_PIN],
        "complete": False,
        "cells": {},
        "torch": str(rr.torch.__version__),
        "numpy": np.__version__,
    }
    args.out.touch(exist_ok=False)

    def work(r, save):
        for key in ("squareD", "squareC"):
            start = cpu.elapsed()
            view, panels, models, unit, cell = rr.replay(key, seed, archives)
            cell["replay_s"] = cpu.elapsed() - start
            r["cells"][key] = cell
            save()
            old = None
            if previous is not None:
                check(
                    all(
                        cell[k] == previous[key][k]
                        for k in ("panel_hashes", "native", "shared_sha", "observation_unit")
                    ),
                    "I-049 cell drift",
                )
                old = previous[key]["hybrid"]
            hybrid = models["hybrid"]
            cell["hybrid"] = analyze(view, panels, unit, rr.opt.api(hybrid), seed, old)
            check(
                rr.opt.snapshot(hybrid) == cell["native"]["hybrid"]["state_sha256"], "mutated fit"
            )
            cell["total_s"] = cpu.elapsed() - start
            save()
        return True

    return cpu.run(
        args.out,
        report,
        900,
        [__file__, metric.__file__, rr.__file__, rr.opt.__file__, *rr.opt.MODULES],
        work,
    )


if __name__ == "__main__":
    raise SystemExit(run())
