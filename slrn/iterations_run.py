"""Track B supplied-routing iteration. Sealed smoke, timing probe, screen and recount."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data.iterations import streams
from eval.iterations import classify, score

from .c4_run import FILES as C4_FILES
from .c4_run import arrays, digest, read, sealed
from .iterations import ARMS, LEARNED, Iteration, initial
from .iterations_fit import config, fit, predict, project, restore, work_audit
from .track_b_run import compare_scores, fingerprint, progress, sha, state, write

ROOT = Path(__file__).resolve().parents[1]
DRAFT = "075650244281a6a2d4f35ea56662060179c0de80075bd2d7bf2cb6ea06ed8eb2"
FILES = (
    *C4_FILES,
    "pyproject.toml",
    "data/iterations.py",
    "slrn/iterations.py",
    "slrn/iterations_fit.py",
    "slrn/iterations_run.py",
    "eval/iterations.py",
    "tests/test_iterations.py",
    "docs/track-b-iterations.md",
    "docs/track-b-iterations-run.md",
)


def pin():
    hashes = {p: sha(ROOT / p) for p in FILES}
    if hashes["docs/track-b-iterations.md"] != DRAFT:
        raise ValueError("registration drift")
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def protocol(mode):
    seed, batches, updates, count, draws = {
        "smoke": (834100, 5, 5, 16, 100),
        "probe": (834200, 1250, 12, 1024, 10000),
        "screen": (834300, 1250, 1250, 1024, 10000),
    }[mode]
    return {
        "mode": mode,
        "seed": seed,
        "batches": batches,
        "updates": updates,
        "count": count,
        "draws": draws,
        "device": "cpu" if mode == "smoke" else "cuda",
        "batch": 192,
        "warm": 2,
    }


def manifest(data):
    book, train, panels = data
    exposure = np.zeros((4, 7), dtype=np.int64)
    for p in train:
        ordered = np.take_along_axis(
            p["triples"][:, :, 2], p["triples"][:, :, 0].argsort(1), axis=1
        )
        for j in range(4):
            exposure[j] += np.bincount(ordered[np.arange(192), p["path"][:, j]], minlength=7)
    return {
        "book": {k: v.tolist() for k, v in book.items()},
        "u4_full_stream_tokens": exposure.tolist(),
        "train": [fingerprint(p) for p in train],
        "panels": {k: fingerprint(p) for k, p in panels.items()},
    }


def check_probe(prior, expected):
    if not expected or not prior or digest(prior["report"]) != expected:
        raise ValueError("reviewed probe required")
    report = prior["report"]
    plan = protocol("probe")
    receipt = prior["plan"]
    if (
        report["mode"] != "probe"
        or report["verdict"] != "timing_only"
        or receipt["hardware"] != ("cpu" if plan["device"] == "cpu" else "NVIDIA GB10")
        or receipt["source"] != pin()
        or receipt["protocol"] != plan
        or receipt["probe"] is not None
        or receipt["protocol_sha256"] != digest(plan)
        or receipt["arms"] != list(ARMS)
    ):
        raise ValueError("probe protocol")
    for key in ("plan", "measurements", "projection"):
        if report["files"][key + ".json"] != digest(prior[key]):
            raise ValueError("embedded probe seal")
    compare_scores(projection(prior["measurements"], plan), prior["projection"])
    return prior["projection"]["include_f"]


def read_probe(path, expected):
    if path is None or not expected:
        raise ValueError("reviewed probe required")
    report = verify(path, expected)
    if report["mode"] != "probe":
        raise ValueError("expected GB10 probe")
    return dict(
        report=report,
        **{k: read(path / (k + ".json")) for k in ("plan", "measurements", "projection")},
    )


def choose(plan, prior, expected):
    if plan["mode"] == "screen":
        return list(ARMS if check_probe(prior, expected) else ARMS[:-1])
    if prior is not None or expected is not None:
        raise ValueError("unexpected probe")
    return list(ARMS)


def projection(measurements, plan):
    return project(measurements["stats"], measurements["through_recount_s"], plan["updates"])


def gram(weights):
    a = weights["address"].astype(float)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-6)
    off = (a @ a.T)[~np.eye(16, dtype=bool)]
    return {"max_abs": float(abs(off).max()), "rms": float(np.mean(off**2) ** 0.5)}


def recount(out, plan, panels, starts, arms, stats):
    files = {"plan.json", "measurements.json", "progress.jsonl", "scores.json", "work.json"}
    if plan["mode"] != "screen":
        files.add("projection.json")
    if set(stats) != set(arms):
        raise ValueError("fit set")

    def get(name):
        files.add(name + ".npz")
        return arrays(out / (name + ".npz"))

    for arm in arms:
        ref = starts[arm]
        if fingerprint(get(arm + "-initial")) != fingerprint(state(Iteration(arm, ref))):
            raise ValueError("initial weights")
        final = get(arm + "-final")
        if set(final) != set(ref) or any(final[k].shape != ref[k].shape for k in ref):
            raise ValueError("final weights")
        if arm == LEARNED:
            address = gram(final)
        trace = get(arm + "-training")
        row = stats[arm]
        if (
            set(trace) != {"trace"}
            or trace["trace"].shape != (plan["updates"], 2)
            or float(trace["trace"][-1, 0]) != row["loss"]
            or not 0 < row["fit_s"] < row["total_s"] < float("inf")
        ):
            raise ValueError("fit trace")
        if plan["device"] == "cuda" and not row["peak_bytes"] > 0:
            raise ValueError("peak bytes")
        tags = {tag for name in panels for tag, _, _ in config(arm, name)}
        if arm == LEARNED:
            tags.add("exp_sample_s")
        if set(row["timing"]) != tags | {"table_s", "prepare_s"} or any(
            not 0 < t < float("inf") for t in row["timing"].values()
        ):
            raise ValueError("inference timing")
    scores = score(panels, arms, lambda a: get(a + "-test"), plan)
    scores["gram"] = address
    scores["correct_per_s"] = {}
    for arm in arms:
        rates = {}
        for tag, seconds in stats[arm]["timing"].items():
            if tag.endswith("_s"):
                continue
            hits = sum(
                v["correct"] for k, v in scores["metrics"][arm].items() if k.endswith("." + tag)
            )
            rates[tag] = hits / seconds
        scores["correct_per_s"][arm] = rates
    return scores, files


def verify(out, expected, probe_sha=None):
    configure("cpu")
    report = sealed(out, expected)
    receipt = read(out / "plan.json")
    plan = protocol(report["mode"])
    arms = choose(plan, receipt["probe"], probe_sha)
    if (
        receipt["source"] != pin()
        or receipt["protocol"] != plan
        or receipt["protocol_sha256"] != digest(plan)
        or receipt["arms"] != arms
        or receipt["hardware"] != ("cpu" if plan["device"] == "cpu" else "NVIDIA GB10")
    ):
        raise ValueError("source or protocol drift")
    data = streams(plan)
    if receipt["manifest"] != manifest(data):
        raise ValueError("stream drift")
    starts = initial(plan["seed"])
    work = read(out / "work.json")
    if work != work_audit(arms):
        raise ValueError("work receipt")
    measurements = read(out / "measurements.json")
    if plan["mode"] != "screen":
        compare_scores(projection(measurements, plan), read(out / "projection.json"))
    scores, files = recount(out, plan, data[2], starts, arms, measurements["stats"])
    if files != set(report["files"]) or report["verdict"] != scores["verdict"]:
        raise ValueError("artifact set or verdict")
    compare_scores(scores, read(out / "scores.json"))
    return report


def replay(out, expected):
    """Diagnostic for cross-host checkpoint arithmetic. Never replaces verification."""
    configure("cpu")
    report = sealed(out, expected)
    plan = protocol(report["mode"])
    receipt = read(out / "plan.json")
    data = streams(plan)
    if receipt["source"] != pin() or manifest(data) != receipt["manifest"]:
        raise ValueError("replay source or stream")
    results = {}
    for arm in receipt["arms"]:
        weights = arrays(out / f"{arm}-final.npz")
        saved = arrays(out / f"{arm}-test.npz")
        fresh, _ = predict(restore(arm, weights, "cpu"), data[2], {**plan, "device": "cpu"})
        if saved.keys() != fresh.keys():
            raise ValueError("replay keys")
        count = changed = ties = 0
        delta = cursor_delta = 0.0
        for key, x in fresh.items():
            y = saved[key]
            if x.shape != y.shape or not np.isfinite(x).all():
                raise ValueError("invalid replay")
            diff = float(abs(x.astype(float) - y).max())
            if key.endswith(".cursor"):
                cursor_delta = max(cursor_delta, diff)
                continue
            delta = max(delta, diff)
            count += len(x)
            changed += int((x.argmax(1) != y.argmax(1)).sum())
            ties += int(((classify(x)[0] < 0) != (classify(y)[0] < 0)).sum())
        results[arm] = {
            "predictions": count,
            "argmax_changes": changed,
            "tie_changes": ties,
            "max_abs_logit": delta,
            "max_abs_cursor": cursor_delta,
        }
    return {"diagnostic_only": results}


def differences(out, expected):
    configure("cpu")
    sealed(out, expected)
    receipt = read(out / "plan.json")
    starts = initial(receipt["protocol"]["seed"])
    result = {}
    for arm in receipt["arms"]:
        weights = arrays(out / f"{arm}-initial.npz")
        result[arm] = {
            k: float(abs(v.numpy() - weights[k]).max())
            for k, v in starts[arm].items()
            if v.numpy().tobytes() != weights[k].tobytes()
        }
    return {"diagnostic_only": result}


def configure(device):
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if (
            os.environ["CUBLAS_WORKSPACE_CONFIG"] not in (":4096:8", ":16:8")
            or not torch.cuda.is_available()
            or torch.cuda.get_device_name() != "NVIDIA GB10"
        ):
            raise ValueError("deterministic GB10 required")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")


def run(out, mode, source, probe_dir=None, probe_sha=None):
    if source != pin():
        raise ValueError("source mismatch")
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("output must be outside source tree")
    plan = protocol(mode)
    device = plan["device"]
    configure(device)
    prior = read_probe(probe_dir, probe_sha) if mode == "screen" else None
    arms = choose(plan, prior, probe_sha)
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

    def save(name, values):
        file = name + ".npz"
        np.savez(out / file, **values)
        if fingerprint(arrays(out / file)) != fingerprint(values):
            raise ValueError("array round trip")
        seal(file)

    try:
        log("prepare", source=source, mode=mode, arms=arms)
        data = streams(plan)
        ids = manifest(data)
        _, train, panels = data
        record(
            "plan.json",
            {
                "source": source,
                "protocol": plan,
                "protocol_sha256": digest(plan),
                "arms": arms,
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
        starts = initial(plan["seed"])
        record("work.json", work_audit(arms))
        stats = {}
        for arm in arms:
            tick = perf_counter()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            stats[arm] = fit(arm, starts[arm], train, plan, save, log)
            stats[arm]["total_s"] = perf_counter() - tick
            stats[arm]["peak_bytes"] = (
                torch.cuda.max_memory_allocated() if device == "cuda" else None
            )
        for arm in arms:
            tick = perf_counter()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            log("evaluate", arm=arm)
            model = restore(arm, arrays(out / f"{arm}-final.npz"), device)
            predictions, timing = predict(model, panels, plan)
            save(arm + "-test", predictions)
            del predictions, model
            stats[arm]["timing"] = timing
            stats[arm]["total_s"] += perf_counter() - tick
            if device == "cuda":
                stats[arm]["peak_bytes"] = max(
                    stats[arm]["peak_bytes"], torch.cuda.max_memory_allocated()
                )
                torch.cuda.reset_peak_memory_stats()
        scores, expected = recount(out, plan, panels, starts, arms, stats)
        record("scores.json", scores)
        if mode == "probe":
            # Include a second pass over evidence as a proxy for post-seal verification.
            replay = streams(plan)
            if manifest(replay) != ids:
                raise ValueError("probe regeneration")
            check, _ = recount(out, plan, replay[2], initial(plan["seed"]), arms, stats)
            compare_scores(check, scores)
            for name, h in files.items():
                if sha(out / name) != h:
                    raise ValueError("probe drift")
        measurements = {"stats": stats, "through_recount_s": perf_counter() - start}
        record("measurements.json", measurements)
        if mode != "screen":
            record("projection.json", projection(measurements, plan))
        log("finish", verdict=scores["verdict"])
        seal("progress.jsonl")
        if (
            source != pin()
            or manifest(data) != ids
            or set(files) != expected
            or any(sha(out / f) != h for f, h in files.items())
        ):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("pin")
    for mode in ("smoke", "probe", "screen", "verify", "replay", "init-diagnostic"):
        sub = subs.add_parser(mode)
        sub.add_argument("--out", type=Path, required=True)
        if mode in ("verify", "replay", "init-diagnostic"):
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
        print(json.dumps(replay(args.out, args.report_sha256)))
    elif args.action == "init-diagnostic":
        print(json.dumps(differences(args.out, args.report_sha256)))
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
