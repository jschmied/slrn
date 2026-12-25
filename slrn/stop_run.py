"""Sealed S vs S+ fixtures, cost probe and two-seed STOP screen."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data.iterations import streams
from eval.iterations import classify, panel_metrics
from eval.stop import decision, lost_pairs, score

from . import iterations_run as original
from .c4_run import arrays, digest, read, sealed
from .iterations import initial
from .iterations_fit import inputs, predict, resources, restore
from .stop_fit import ARMS, fit
from .track_b_run import compare_scores, fingerprint, progress, sha, write

DRAFT = "573b0f2eef161a748608ad95d533269479fe3f65aaa0e7c8ca0f536df818b574"
FILES = (
    "docs/track-b-stop.md",
    "docs/track-b-stop-run.md",
    "eval/stop.py",
    "slrn/stop_fit.py",
    "slrn/stop_run.py",
    "tests/test_stop.py",
)


def pin():
    hashes = {p: sha(original.ROOT / p) for p in FILES}
    if hashes["docs/track-b-stop.md"] != DRAFT:
        raise ValueError("registration drift")
    hashes["iterations"] = original.pin()
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def protocol(mode):
    seeds = {"smoke": [835100], "probe": [835200], "screen": [835300, 835400]}[mode]
    return [dict(original.protocol(mode), seed=s) for s in seeds]


def projection(measurements, plans):
    (plan,) = plans
    elapsed = measurements["through_recount_s"]
    detail = {}
    for arm in ARMS:
        row = measurements["stats"][str(plan["seed"])][arm]
        a = np.array(row["samples"], dtype=float)
        if (
            a.shape != (plan["updates"] - 2,)
            or not np.isfinite(a).all()
            or (a <= 0).any()
            or not a.sum() <= row["fit_s"] <= row["total_s"]
        ):
            raise ValueError("probe samples")
        med = float(np.median(a))
        detail[arm] = {
            "update_median": med,
            "update_mad": float(np.median(abs(a - med))),
            "fit_s": 1250 * med,
            "remaining_s": (1250 - plan["updates"]) * med,
        }
    if (
        not sum(r["total_s"] for r in measurements["stats"][str(plan["seed"])].values())
        <= elapsed
        < float("inf")
    ):
        raise ValueError("probe elapsed")
    estimate = elapsed + sum(d["remaining_s"] for d in detail.values())
    return {"arms": detail, "per_seed_s": estimate, "both_seeds_s": 2 * estimate}


def check_plan(receipt, plans):
    if (
        receipt["source"] != pin()
        or receipt["protocol"] != plans
        or receipt["protocol_sha256"] != digest(plans)
        or receipt["arms"] != list(ARMS)
        or receipt["work"] != resources("S")
        or receipt["hardware"] != ("cpu" if plans[0]["device"] == "cpu" else "NVIDIA GB10")
    ):
        raise ValueError("source or protocol drift")


def check_probe(mode, prior, expected):
    if mode != "screen":
        if prior is not None or expected is not None:
            raise ValueError("unexpected probe")
        return
    if not prior or not expected or digest(prior["report"]) != expected:
        raise ValueError("reviewed probe required")
    report = prior["report"]
    plans = protocol("probe")
    if (
        report["mode"] != "probe"
        or report["verdict"] != "timing_only"
        or prior["plan"]["probe"] is not None
    ):
        raise ValueError("probe protocol")
    for key in ("plan", "measurements", "projection"):
        if report["files"][key + ".json"] != digest(prior[key]):
            raise ValueError("embedded probe seal")
    check_plan(prior["plan"], plans)
    compare_scores(projection(prior["measurements"], plans), prior["projection"])


def probe_record(path, expected):
    if path is None or not expected:
        raise ValueError("reviewed probe required")
    report = verify(path, expected)
    if report["mode"] != "probe":
        raise ValueError("expected GB10 probe")
    return dict(
        report=report,
        **{k: read(path / (k + ".json")) for k in ("plan", "measurements", "projection")},
    )


def inspect_fit(plan, arm, start, final, trace, row):
    if set(final) != set(start) or any(final[k].shape != start[k].shape for k in start):
        raise ValueError("final weights")
    if set(trace) != {"trace"} or trace["trace"].shape != (plan["updates"], 4):
        raise ValueError("fit trace")
    ce, reg, total, _norm = trace["trace"].T
    if (
        (trace["trace"] < 0).any()
        or not np.array_equal(total, ce + reg if arm == "S+" else ce)
        or float(total[-1]) != row["total"]
        or not 0 < row["fit_s"] < row["total_s"] < float("inf")
    ):
        raise ValueError("loss accounting")
    if plan["mode"] == "screen" and row["samples"]:
        raise ValueError("unexpected samples")
    if plan["device"] == "cuda" and not row["peak_bytes"] > 0:
        raise ValueError("peak bytes")
    if set(row["timing"]) != {"table_s", "prepare_s", "0", "1", "2", "3", "4", "7", "8"} or any(
        not 0 < t < float("inf") for t in row["timing"].values()
    ):
        raise ValueError("inference timing")


def recount(out, plan, data, stats):
    seed = str(plan["seed"])
    start = initial(plan["seed"])["S"]
    expected = fingerprint({k: v.numpy() for k, v in start.items()})
    files = set()

    def get(arm, key):
        name = f"{seed}-{arm}-{key}.npz"
        files.add(name)
        return arrays(out / name)

    if set(stats) != set(ARMS):
        raise ValueError("fit set")
    for arm in ARMS:
        if fingerprint(get(arm, "initial")) != expected:
            raise ValueError("initial weights")
        inspect_fit(plan, arm, start, get(arm, "final"), get(arm, "training"), stats[arm])
    result = score(data[2], lambda a: get(a, "test"), plan)
    return result, files


def verify(out, expected, probe_sha=None):
    original.configure("cpu")
    report = sealed(out, expected)
    mode = report["mode"]
    plans = protocol(mode)
    receipt = read(out / "plan.json")
    check_plan(receipt, plans)
    check_probe(mode, receipt["probe"], probe_sha)
    measurements = read(out / "measurements.json")
    seeds = {str(p["seed"]) for p in plans}
    if set(measurements["stats"]) != seeds or set(receipt["manifest"]) != seeds:
        raise ValueError("seed set")
    files = {"plan.json", "measurements.json", "progress.jsonl", "scores.json"}
    if mode != "screen":
        files.add("projection.json")
        compare_scores(projection(measurements, plans), read(out / "projection.json"))
    results = {}
    for plan in plans:
        seed = str(plan["seed"])
        data = streams(plan)
        if original.manifest(data) != receipt["manifest"][seed]:
            raise ValueError("stream drift")
        results[seed], names = recount(out, plan, data, measurements["stats"][seed])
        files.update(names)
    scores = dict(decision(mode, results), seeds=results)
    if set(report["files"]) != files or report["verdict"] != scores["verdict"]:
        raise ValueError("artifact set or verdict")
    compare_scores(scores, read(out / "scores.json"))
    return report


def run(out, mode, source, probe_dir=None, probe_sha=None):
    if source != pin():
        raise ValueError("source mismatch")
    if out.resolve().is_relative_to(original.ROOT):
        raise ValueError("output must be outside source tree")
    plans = protocol(mode)
    device = plans[0]["device"]
    original.configure(device)
    prior = probe_record(probe_dir, probe_sha) if mode == "screen" else None
    check_probe(mode, prior, probe_sha)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = perf_counter()
    files = {}

    def log(phase, **fields):
        progress(out, start, phase, **fields)

    def seal(name):
        if name in files:
            raise ValueError("duplicate receipt")
        files[name] = sha(out / name)

    def record(name, value):
        write(out / name, value)
        seal(name)

    def save(seed, arm, key, values):
        name = f"{seed}-{arm}-{key}.npz"
        np.savez(out / name, **values)
        if fingerprint(arrays(out / name)) != fingerprint(values):
            raise ValueError("array round trip")
        seal(name)

    try:
        log("prepare", source=source, mode=mode)
        banks = {str(p["seed"]): streams(p) for p in plans}
        ids = {k: original.manifest(v) for k, v in banks.items()}
        record(
            "plan.json",
            {
                "source": source,
                "protocol": plans,
                "protocol_sha256": digest(plans),
                "arms": list(ARMS),
                "work": resources("S"),
                "manifest": ids,
                "probe": prior,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "numpy": np.__version__,
                "hardware": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            },
        )
        stats = {}
        for plan in plans:
            seed = str(plan["seed"])
            init = initial(plan["seed"])["S"]
            stats[seed] = {}
            for arm in ARMS:
                tick = perf_counter()
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                row = fit(
                    arm,
                    init,
                    banks[seed][1],
                    plan,
                    lambda k, v, s=seed, a=arm: save(s, a, k, v),
                    log,
                )
                row["total_s"] = perf_counter() - tick
                row["peak_bytes"] = torch.cuda.max_memory_allocated() if device == "cuda" else None
                stats[seed][arm] = row
        results = {}
        for plan in plans:
            seed = str(plan["seed"])
            data = banks[seed]
            for arm in ARMS:
                tick = perf_counter()
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                log("evaluate", seed=seed, arm=arm)
                model = restore("S", arrays(out / f"{seed}-{arm}-final.npz"), device)
                row = stats[seed][arm]
                predictions, row["timing"] = predict(model, data[2], plan)
                save(seed, arm, "test", predictions)
                del predictions, model
                row["total_s"] += perf_counter() - tick
                if device == "cuda":
                    row["peak_bytes"] = max(row["peak_bytes"], torch.cuda.max_memory_allocated())
            results[seed], _ = recount(out, plan, data, stats[seed])
            if original.manifest(data) != ids[seed]:
                raise ValueError("bank mutation")
            if mode == "probe":
                fresh = streams(plan)
                if original.manifest(fresh) != ids[seed]:
                    raise ValueError("probe regeneration")
                check, _ = recount(out, plan, fresh, stats[seed])
                compare_scores(results[seed], check)
        scores = dict(decision(mode, results), seeds=results)
        record("scores.json", scores)
        measurements = {"stats": stats, "through_recount_s": perf_counter() - start}
        record("measurements.json", measurements)
        if mode != "screen":
            record("projection.json", projection(measurements, plans))
        log("finish", verdict=scores["verdict"])
        seal("progress.jsonl")
        if source != pin() or any(sha(out / f) != h for f, h in files.items()):
            raise ValueError("preseal drift")
        write(
            out / "report.json",
            {
                "mode": mode,
                "files": files,
                "verdict": scores["verdict"],
                "elapsed_s": perf_counter() - start,
            },
        )
        report = sha(out / "report.json")
        verify(out, report, probe_sha)
        return report
    except BaseException as exc:
        write(out / "interrupted.json", {"error": repr(exc)})
        raise


@torch.no_grad()
def drift64(weights, panel, saved):
    """Follow integer links directly in double precision, without the one-hot bank."""
    model = restore("S", weights, "cpu").double()
    values, head, actions, _ = model.tables()
    table = actions[0].reshape(7, 4, 4, 4)
    stop = table[6]
    eye = torch.eye(4, dtype=torch.float64)
    residuals = {}
    for power in (1, 4):
        diff = torch.linalg.matrix_power(stop, power) - eye
        residuals[str(power)] = {
            "frobenius": diff.norm().item(),
            "lanes": torch.linalg.matrix_norm(diff).tolist(),
        }
    triples, q, start = inputs(panel, "cpu")
    rows = torch.arange(len(q))
    ordered = triples[rows[:, None], triples[:, :, 0].argsort(1)]
    h = values[start].reshape(-1, 4, 4, 1)
    target = panel["target"]
    steps = {}
    for k in range(1, 9):
        q, token = ordered[rows, q, 1:].unbind(1)
        if not bool(((token == 6) == (k > 4)).all()):
            raise ValueError("unexpected STOP depth")
        h = table[token] @ h
        if k < 4:
            continue
        z = (h.flatten(1) @ head.T).numpy()
        metric, hit, _ = panel_metrics(z, target, True)
        if k == 4:
            z4, h4 = z, hit
        metric.update(max_drift_from_4=float(abs(z - z4).max()), regressions=int((h4 & ~hit).sum()))
        steps[str(k)] = metric
    original_hits = [panel_metrics(saved[f"4-last.{k}"], target, True)[1] for k in (4, 8)]
    return {
        "stop": residuals,
        "steps": steps,
        "lost": lost_pairs(z4, z, target, h4 & ~hit),
        "on_saved_losses": lost_pairs(z4, z, target, original_hits[0] & ~original_hits[1]),
    }


def replay(out, expected):
    original.configure("cpu")
    report = sealed(out, expected)
    plans = protocol(report["mode"])
    receipt = read(out / "plan.json")
    check_plan(receipt, plans)
    results = {}
    for plan in plans:
        seed = str(plan["seed"])
        data = streams(plan)
        if original.manifest(data) != receipt["manifest"][seed]:
            raise ValueError("replay stream")
        results[seed] = {}
        for arm in ARMS:
            weights = arrays(out / f"{seed}-{arm}-final.npz")
            saved = arrays(out / f"{seed}-{arm}-test.npz")
            fresh, _ = predict(restore("S", weights, "cpu"), data[2], dict(plan, device="cpu"))
            if saved.keys() != fresh.keys():
                raise ValueError("replay keys")
            changes = ties = count = 0
            delta = 0.0
            for key, x in fresh.items():
                y = saved[key]
                if x.shape != y.shape:
                    raise ValueError("replay shape")
                delta = max(delta, float(abs(x.astype(float) - y).max()))
                changes += int((x.argmax(1) != y.argmax(1)).sum())
                ties += int(((classify(x)[0] < 0) != (classify(y)[0] < 0)).sum())
                count += len(x)
            results[seed][arm] = {
                "predictions": count,
                "argmax_changes": changes,
                "tie_changes": ties,
                "max_abs_logit": delta,
                "fp64": drift64(weights, data[2]["4-last"], saved),
            }
    return {"diagnostic_only": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("pin")
    for mode in ("smoke", "probe", "screen", "verify", "replay"):
        sub = subs.add_parser(mode)
        sub.add_argument("--out", type=Path, required=True)
        if mode in ("verify", "replay"):
            sub.add_argument("--report-sha256", required=True)
        else:
            sub.add_argument("--source-sha256", required=True)
        if mode == "screen":
            sub.add_argument("--probe", type=Path, required=True)
        if mode in ("screen", "verify"):
            sub.add_argument("--probe-sha256", required=mode == "screen")
    args = parser.parse_args()
    if args.action == "pin":
        print(pin())
    elif args.action == "verify":
        print("verified", verify(args.out, args.report_sha256, args.probe_sha256)["verdict"])
    elif args.action == "replay":
        print(json.dumps(replay(args.out, args.report_sha256), allow_nan=False))
    else:
        print(
            "report_sha256",
            run(
                args.out,
                args.action,
                args.source_sha256,
                getattr(args, "probe", None),
                getattr(args, "probe_sha256", None),
            ),
        )


if __name__ == "__main__":
    main()
