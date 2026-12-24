"""C4 stage gate, immutable receipts and CPU-only offline recount."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data.c4 import LAWS, streams
from eval.c4 import diagnostic, panel_metrics, score

from .c4 import ARMS, Bank
from .c4_fit import fit, inputs, predict, probe, project, restore
from .dihedral_run import SOURCES as TRANSFER
from .track_b_run import SOURCES as STAGE
from .track_b_run import compare_scores, fingerprint, load, progress, sha, state, write

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    *TRANSFER,
    *STAGE,
    "slrn/__init__.py",
    "data/__init__.py",
    "eval/__init__.py",
    "slrn/model.py",
    "slrn/scan_ref.py",
    "slrn/spectral_state.py",
    "data/c4.py",
    "eval/c4.py",
    "slrn/c4.py",
    "slrn/c4_fit.py",
    "slrn/c4_run.py",
    "tests/test_c4.py",
    "docs/track-b-c4.md",
    "docs/track-b-c4-run.md",
)
DRAFT = "6c772f8ef67eaf613769393080bef185cafb15e779203069b53841a07c3f541a"


def pin():
    hashes = {f: sha(ROOT / f) for f in FILES}
    if hashes["docs/track-b-c4.md"] != DRAFT:
        raise ValueError("registration drift")
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def protocol(mode):
    seed, batch, warm, main, diag, count, repeats, draws = {
        "smoke": (833100, 12, 1, 1, 12, 12, 1, 100),
        "probe": (833200, 192, 1, 1, 0, 192, 5, 0),
        "screen": (833300, 192, 100, 50, 256, 1024, 0, 10000),
    }[mode]
    return {
        "mode": mode,
        "seed": seed,
        "batch": batch,
        "warm": warm,
        "main": main,
        "diag": diag,
        "count": count,
        "repeats": repeats,
        "draws": draws,
        "device": "cpu" if mode == "smoke" else "cuda",
    }


def frequencies(panel):
    n_ops = panel["ops"].shape[1]
    at = panel["at"]
    gaps = np.diff(at, axis=1, prepend=0, append=n_ops)

    def hist(a):
        x, y = np.unique(a, return_counts=True)
        return {str(k): int(v) for k, v in zip(x, y, strict=True)}

    return {
        **{k: hist(panel[k]) for k in ("keys", "values", "ops", "group", "cyclic", "target")},
        "sites": hist(panel["sites"][panel["sites"] >= 0]),
        "gaps": hist(gaps),
        "lags": hist(n_ops - at),
    }


def manifest(data):
    book, train, diag, final = data

    def describe(panels):
        return {
            k: {"sha256": fingerprint(v), "frequencies": frequencies(v)} for k, v in panels.items()
        }

    groups = {}
    for batch in train:
        key = f"{batch['keys'].shape[1]}-{batch['ops'].shape[1]}"
        groups.setdefault(key, []).append(batch)
    coverage = {
        key: frequencies({k: np.concatenate([p[k] for p in batches]) for k in batches[0]})
        for key, batches in groups.items()
    }
    return {
        "train_frequencies": coverage,
        "book": {k: v.tolist() for k, v in book.items()},
        "train": [fingerprint(p) for p in train],
        "diagnostic": describe(diag),
        "final": describe(final),
    }


def read(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(
        (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    ).hexdigest()


def sealed(out, expected):
    if (out / "interrupted.json").exists():
        raise ValueError("interrupted run")
    if sha(out / "report.json") != expected:
        raise ValueError("report seal")
    report = read(out / "report.json")
    files = report["files"]
    if set(files) != {p.name for p in out.iterdir()} - {"report.json"} or any(
        (out / f).is_symlink() or sha(out / f) != h for f, h in files.items()
    ):
        raise ValueError("file seal")
    return report


def check_probe(prior, expected):
    if not expected or not prior or digest(prior["report"]) != expected:
        raise ValueError("reviewed probe required")
    report = prior["report"]
    plan = protocol("probe")
    if (
        report["mode"] != "probe"
        or report["verdict"] != "timing_only"
        or prior["plan"]["source"] != pin()
        or prior["plan"]["protocol"] != plan
        or prior["plan"]["probe"] is not None
        or digest(plan) != prior["plan"]["protocol_sha256"]
    ):
        raise ValueError("probe protocol")
    for k in ("plan", "measurements", "scores"):
        if report["files"][k + ".json"] != digest(prior[k]):
            raise ValueError("embedded probe seal")
    compare_scores(project(prior["measurements"], plan), prior["scores"]["projection"])


def read_probe(path, expected):
    if path is None or not expected:
        raise ValueError("reviewed probe required")
    report = verify(path, expected)
    if report["mode"] != "probe":
        raise ValueError("expected GB10 probe")
    prior = {
        "report": report,
        **{k: read(path / (k + ".json")) for k in ("plan", "measurements", "scores")},
    }
    check_probe(prior, expected)
    return prior


def arrays(path):
    data = load(path)
    if not data or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in data.values()):
        raise ValueError(f"invalid float arrays {path.name}")
    return data


def differences(out, expected):
    """Report portability differences without issuing a verdict or relaxing verification."""
    report = sealed(out, expected)
    if report["mode"] == "probe":
        raise ValueError("no fitted starts")
    seed = protocol(report["mode"])["seed"]
    result = {}
    for arm in ARMS:
        a, b = [arrays(out / f"{arm}-{law}-initial.npz") for law in LAWS]
        if fingerprint(a) != fingerprint(b):
            raise ValueError("unpaired starts")
        ref = state(Bank(arm, seed + 1))
        result[arm] = {
            k: float(abs(a[k] - v).max()) for k, v in ref.items() if a[k].tobytes() != v.tobytes()
        }
    return {"diagnostic_only": result}


def check_fit(out, arm, law, plan, steps, stats, expected):
    name = f"{arm}-{law}"

    def get(tag):
        file = f"{name}-{tag}.npz"
        expected.add(file)
        return arrays(out / file)

    start = get("initial")
    model = Bank(arm, plan["seed"] + 1)
    if fingerprint(start) != fingerprint(state(model)):
        raise ValueError("initial weights")
    final = get("final")
    model.load_state_dict({k: torch.from_numpy(a) for k, a in final.items()}, strict=True)
    if fingerprint(state(model)) != fingerprint(final):
        raise ValueError("final weights")
    trace = get("training")
    if (
        set(trace) != {"trace"}
        or trace["trace"].shape != (steps, 2)
        or stats["loss"] != trace["trace"][-1, 0]
        or not 0 < stats["fit_s"] < float("inf")
        or stats["scale"] != model.scale
    ):
        raise ValueError("fit trace")
    return fingerprint(start)


@torch.no_grad()
def inspect_model(model):
    a = model.double().addresses()
    gram = (a @ a.T).numpy()
    off = gram[~np.eye(24, dtype=bool)]
    if not torch.isfinite(model.transitions()).all():
        raise ValueError("transition table")
    return {"max_abs_offdiag": float(abs(off).max()), "rms_offdiag": float(np.mean(off**2) ** 0.5)}


@torch.no_grad()
def commuting_review(out, panels, metrics, plan):
    model = restore("C", {**plan, "device": "cpu"}, arrays(out / "C-group-final.npz")).double()
    review = {}
    for k, p in panels.items():
        swaps = int(k.split("-")[-1])
        if swaps and metrics[k]["changed_both"]["hits"]:
            logits = np.concatenate(
                [
                    model.counted(*inputs(p, "cpu", i, i + 192)).numpy()
                    for i in range(0, len(p["keys"]), 192)
                ]
            )
            left, right = np.split(logits, 2)
            review[k] = {
                "same_logits": np.array_equal(left, right),
                "fp64": panel_metrics(p, "group", logits, swaps)[0],
            }
    return review


def recount(out, plan, data):
    _, train, diag, final = data
    expected = {"plan.json", "progress.jsonl", "scores.json"}
    scores = {}
    if plan["mode"] != "screen":
        expected.add("measurements.json")
        scores["projection"] = project(read(out / "measurements.json"), plan)
        if plan["mode"] == "probe":
            return {**scores, "verdict": "timing_only"}, expected
    expected.update(("fits.json", "diagnostic.npz"))
    stats = read(out / "fits.json")
    if set(stats) != {f"{a}-{l}" for a in ARMS for l in LAWS}:
        raise ValueError("fit set")
    cpu = {**plan, "device": "cpu"}
    grams = {}
    for arm in ARMS:
        starts = []
        for law in LAWS:
            name = f"{arm}-{law}"
            starts.append(check_fit(out, arm, law, plan, len(train), stats[name], expected))
            grams[name] = inspect_model(restore(arm, cpu, arrays(out / f"{name}-final.npz")))
        if starts[0] != starts[1]:
            raise ValueError("unpaired starts")
    scores["gram"] = grams
    scores["diagnostic"] = diagnostic(diag, arrays(out / "diagnostic.npz"))
    if scores["diagnostic"]["pass"] or plan["mode"] == "smoke":

        def raw(name):
            expected.add(name + "-test.npz")
            return arrays(out / (name + "-test.npz"))

        scores.update(score(final, raw, plan))
        if scores["verdict"] == "review_commuting_pair":
            scores["commuting_review"] = commuting_review(
                out, final, scores["metrics"]["C-group"], plan
            )
    else:
        scores["verdict"] = "diagnose_positive_control"
    if plan["mode"] == "smoke":
        scores["fixture_outcome"] = scores["verdict"]
        scores["verdict"] = "smoke_only"
    return scores, expected


def verify(out, expected, probe_sha=None):
    report = sealed(out, expected)
    receipt = read(out / "plan.json")
    plan = protocol(report["mode"])
    if (
        receipt["source"] != pin()
        or receipt["protocol"] != plan
        or receipt["protocol_sha256"] != digest(plan)
    ):
        raise ValueError("source or protocol drift")
    if plan["mode"] == "screen":
        check_probe(receipt["probe"], probe_sha)
    elif receipt["probe"] is not None:
        raise ValueError("unexpected probe")
    data = streams(plan)
    if receipt["manifest"] != manifest(data):
        raise ValueError("stream drift")
    scores, files = recount(out, plan, data)
    if files != set(report["files"]) or report["verdict"] != scores["verdict"]:
        raise ValueError("artifact set or verdict")
    compare_scores(scores, read(out / "scores.json"))
    return report


def run(out, mode, source, probe_dir=None, probe_sha=None):
    if source != pin():
        raise ValueError("source mismatch")
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("output must be outside source tree")
    plan = protocol(mode)
    device = plan["device"]
    prior = read_probe(probe_dir, probe_sha) if mode == "screen" else None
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

    def checkpoint(arm, law):
        return restore(arm, plan, arrays(out / f"{arm}-{law}-final.npz"))

    try:
        log("prepare", source=source, mode=mode)
        data = streams(plan)
        ids = manifest(data)
        _, train, diag, final = data
        record(
            "plan.json",
            {
                "source": source,
                "protocol": plan,
                "protocol_sha256": digest(plan),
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
        if mode != "screen":
            grid = {}
            ordinary = {
                k: {field: a[: plan["batch"]] for field, a in p.items()}
                for k, p in final.items()
                if k.endswith("-0")
            }
            for arm in ARMS:
                log("probe", arm=arm)
                grid[arm] = probe(arm, plan, train, ordinary)
            record("measurements.json", grid)
        if mode != "probe":
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            stats = {}
            for arm in ARMS:
                for law in LAWS:
                    stats[f"{arm}-{law}"] = fit(arm, law, train, plan, save, log)
            record("fits.json", stats)
            z = predict(checkpoint("C", "cyclic"), diag, plan, diagnostic=True)
            save("diagnostic", z)
            ok = diagnostic(diag, z)["pass"]
            log("gate", passed=ok, forced_fixture=mode == "smoke")
            if ok or mode == "smoke":
                for arm in ARMS:
                    for law in LAWS:
                        log("evaluate", arm=arm, law=law)
                        tick = perf_counter()
                        predictions = predict(checkpoint(arm, law), final, plan)
                        log("evaluated", arm=arm, law=law, elapsed_s=perf_counter() - tick)
                        save(f"{arm}-{law}-test", predictions)
                        del predictions
        result, expected = recount(out, plan, data)
        record("scores.json", result)
        log("finish", verdict=result["verdict"])
        seal("progress.jsonl")
        if (
            source != pin()
            or manifest(data) != ids
            or set(files) != expected
            or any(sha(out / f) != h for f, h in files.items())
        ):
            raise ValueError("preseal drift")
        peak = None
        if device == "cuda":
            peak = (
                max(row["peak_bytes"] for rows in grid.values() for row in rows.values())
                if mode == "probe"
                else torch.cuda.max_memory_allocated()
            )
        write(
            out / "report.json",
            {
                "mode": mode,
                "files": files,
                "verdict": result["verdict"],
                "elapsed_s": perf_counter() - start,
                "peak_bytes": peak,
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
    for mode in ("smoke", "probe", "screen", "verify", "init-diagnostic"):
        sub = subs.add_parser(mode)
        sub.add_argument("--out", type=Path, required=True)
        if mode in ("verify", "init-diagnostic"):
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
