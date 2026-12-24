"""First-seed C3. Offline verification rebuilds inputs and recounts saved predictions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data.c3 import LAWS, LENGTHS, LONG, MAIN_CYCLES, WARM, WARM_CYCLES, streams
from eval.c3 import gate, screen_scores, summarize

from .c3 import ARMS, PARAMETERS
from .c3_fit import estimate, fit, mechanism, overfit, predict, probe_arm, reload
from .track_b_run import compare_scores, fingerprint, load, progress, sha, state, write

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "data/c3.py",
    "slrn/c3.py",
    "slrn/c3_fit.py",
    "slrn/c3_run.py",
    "eval/c3.py",
    "slrn/cg_k.py",
    "slrn/track_b_run.py",
    "docs/track-b-c3.md",
)
FIRST = ("Q", "C")


def pin():
    return hashlib.sha256(
        json.dumps({f: sha(ROOT / f) for f in SOURCES}, sort_keys=True).encode()
    ).hexdigest()


def protocol(mode):
    # The disposable streams use distinct seed namespaces. No scored-seed override.
    seed, cycles, pairs, diagnostic, test, repeats, overfit_steps, draws = {
        "smoke": (819100, 2, 16, 32, 32, 1, 5, 100),
        "probe": (819200, 1, 96, 256, 64, 5, 2000, 100),
        "screen": (819300, MAIN_CYCLES, 96, 256, 2048, 0, 0, 10000),
    }[mode]
    return {
        "mode": mode,
        "seed": seed,
        "warm_cycles": WARM_CYCLES if mode == "screen" else 1,
        "cycles": cycles,
        "pairs": pairs,
        "diagnostic": diagnostic,
        "test": test,
        "repeats": repeats,
        "overfit": overfit_steps,
        "draws": draws,
        "device": "cpu" if mode == "smoke" else "cuda",
        "lengths": list(LENGTHS + LONG),
    }


def manifest(data):
    book, train, diag, test = data
    return {
        "codebook": {k: v.tolist() for k, v in book.items()},
        "train": [fingerprint(d) for d in train],
        "diagnostic": {str(k): fingerprint(v) for k, v in diag.items()},
        "test": {str(k): fingerprint(v) for k, v in test.items()},
    }


def calibration(out):
    a = load(out / "tiny-overfit.npz")
    z = a["logits"]
    if z.shape != (5, 8, 8):
        raise ValueError("calibration dimensions")
    good = (z.argmax(-1) == np.arange(8)) & ((z == z.max(-1, keepdims=True)).sum(-1) == 1)
    return {"hits": good.sum(1).tolist(), "per_length": 8, "memorized": bool(good.all())}


def read_diag(out, data):
    book, _, diag, _ = data
    raw = {a + "-" + law: load(out / f"{a}-{law}-diag.npz") for a in FIRST for law in LAWS}
    return summarize(raw, diag, book)


def run_fits(out, plan, data, save, log, limited):
    book, train, diag, test = data
    fits = {}

    def train_group(group):
        for arm in group:
            for law in LAWS:
                name = arm + "-" + law
                log("start_fit", arm=name)
                fits[name] = fit(arm, law, train, plan, save, log, limited)
                log("finish_fit", arm=name, seconds_fit=fits[name]["fit_s"])

    def evaluate(name, phase, panels):
        arm, _law, *suffix = name.split("-")
        path = out / (name + (".npz" if suffix else "-final.npz"))
        weights = load(path)
        model = reload(arm, plan["seed"] + 1, weights, plan["device"])
        if fingerprint(state(model)) != fingerprint(weights):
            raise ValueError("reload drift")
        start = perf_counter()
        save(name + "-" + phase, predict(model, panels, plan["device"]))
        log(phase, arm=name, elapsed=perf_counter() - start)
        if arm != "Tiny":
            length = max(panels)
            fits[name][f"mechanism_{length}"] = mechanism(model.cpu(), book, panels[length])

    train_group(FIRST)
    for name in fits:
        evaluate(name, "diag", diag)
    decision = gate(read_diag(out, data))
    log("gate", decision=decision)
    if decision == "expand" or plan["mode"] == "smoke":
        train_group(ARMS[2:])
        for name in [*fits, "Tiny-Q8-budget", "Tiny-Z8-budget"]:
            evaluate(name, "test", test)
    return fits


def recount(out, plan, data):
    result = {}
    if plan["mode"] != "screen":
        result["tiny_z8"] = calibration(out)
        result["estimate"] = estimate(json.loads((out / "probe.json").read_text()))
    if plan["mode"] != "probe":
        diagnostic = read_diag(out, data)
        result["diagnostic"] = diagnostic[0]
        result["gate"] = gate(diagnostic)
        result["verdict"] = result["gate"]
        if result["gate"] == "expand" or plan["mode"] == "smoke":
            raw = {f.stem.removesuffix("-test"): load(f) for f in out.glob("*-test.npz")}
            result.update(screen_scores(raw, data[3], data[0], plan))
    if plan["mode"] != "screen":
        result["verdict"] = "diagnostic_only"
    return result


def check_files(out, plan, result, limited):
    expected = {"plan.json", "progress.jsonl", "scores.json"}

    def check(name):
        expected.add(name + ".npz")
        a = load(out / (name + ".npz"))
        if not a or not all(np.isfinite(v).all() for v in a.values()):
            raise ValueError(f"nonfinite {name}")
        return a

    if plan["mode"] != "screen":
        expected.add("probe.json")
        check("tiny-overfit-final")
        if check("tiny-overfit")["trace"].shape != (plan["overfit"], 2):
            raise ValueError("overfit trace")
        for arm in ARMS:
            check(arm + "-probe-final")
            check(arm + "-probe")
    if plan["mode"] != "probe":
        expected.add("fits.json")
        fits = json.loads((out / "fits.json").read_text())
        full = "metrics" in result
        arms = ARMS if full else FIRST
        if set(fits) != {a + "-" + law for a in arms for law in LAWS}:
            raise ValueError("fit set")
        for arm in arms:
            starts = []
            for law in LAWS:
                name = arm + "-" + law
                starts.append(fingerprint(check(name + "-initial")))
                final = check(name + "-final")
                if sum(x.size for x in final.values()) != PARAMETERS[arm]:
                    raise ValueError("weights")
                trace = check(name + "-training")["trace"]
                steps = len(WARM) * plan["warm_cycles"] + len(LENGTHS) * plan["cycles"]
                if trace.shape != (steps, 2) or fits[name]["loss"] != trace[-1, 0]:
                    raise ValueError("trace")
                if arm in FIRST:
                    check(name + "-diag")
                if full:
                    check(name + "-test")
                if arm == "Tiny":
                    check(name + "-budget")
                    check(name + "-budget-test")
                    if not 0 < limited < plan["cycles"]:
                        raise ValueError("budget checkpoint")
            if starts[0] != starts[1]:
                raise ValueError("unpaired starts")
    return expected


def verify(out, expected):
    if sha(out / "report.json") != expected or (out / "interrupted.json").exists():
        raise ValueError("report seal")
    report = json.loads((out / "report.json").read_text())
    actual = {p.name for p in out.iterdir()} - {"report.json"}
    if set(report["files"]) != actual or any(
        sha(out / name) != h for name, h in report["files"].items()
    ):
        raise ValueError("file seal")
    receipt = json.loads((out / "plan.json").read_text())
    plan = protocol(report["mode"])
    if plan != receipt["protocol"] or receipt["source"] != pin():
        raise ValueError("source or protocol drift")
    data = streams(plan)
    if receipt["manifest"] != manifest(data):
        raise ValueError("stream drift")
    result = recount(out, plan, data)
    limited = receipt["proxy_cycles"]
    if plan["mode"] == "screen" and (
        limited != receipt["probe"]["estimate"]["proxy_cycles"]
        or receipt["probe"]["estimate"]["proxy_step"]
        != (len(WARM) * plan["warm_cycles"] + len(LENGTHS) * limited)
        or not 0 < limited < plan["cycles"]
        or len(receipt["probe"]["sha256"]) != 64
    ):
        raise ValueError("missing probe")
    if check_files(out, plan, result, limited) != actual:
        raise ValueError("artifact set")
    compare_scores(result, json.loads((out / "scores.json").read_text()))
    if result["verdict"] != report["verdict"]:
        raise ValueError("verdict drift")
    return report


def run(out, mode, source, probe=None, probe_sha=None):
    if source != pin():
        raise ValueError("source mismatch")
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("output must be outside the source tree")
    plan = protocol(mode)
    device = plan["device"]
    limited = 1
    prior = None
    if mode == "screen":
        if not probe or not probe_sha or verify(probe, probe_sha)["mode"] != "probe":
            raise ValueError("sealed probe required")
        p = json.loads((probe / "scores.json").read_text())
        prior = {"sha256": probe_sha, "estimate": p["estimate"], "tiny_z8": p["tiny_z8"]}
        limited = prior["estimate"]["proxy_cycles"]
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

    def save(name, values):
        name += ".npz"
        if not all(np.isfinite(v).all() for v in values.values()):
            raise ValueError(f"nonfinite {name}")
        np.savez(out / name, **values)
        seal(name)
        if fingerprint(load(out / name)) != fingerprint(values):
            raise ValueError("array round trip")

    def record(name, value):
        write(out / name, value)
        seal(name)

    try:
        log("prepare", source=source, mode=mode)
        data = streams(plan)
        ids = manifest(data)
        record(
            "plan.json",
            {
                "protocol": plan,
                "source": source,
                "manifest": ids,
                "probe": prior,
                "proxy_cycles": limited,
                "torch": str(torch.__version__),
                "numpy": np.__version__,
                "cuda": torch.version.cuda,
                "hardware": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            },
        )
        if mode != "screen":
            probes = {}
            for arm in ARMS:
                log("probe", arm=arm)
                probes[arm] = probe_arm(arm, plan, data[1], data[3], save)
            record("probe.json", probes)
            log("overfit")
            overfit(plan, data[2], save)
        if mode != "probe":
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            record("fits.json", run_fits(out, plan, data, save, log, limited))
        result = recount(out, plan, data)
        record("scores.json", result)
        log("finish", verdict=result["verdict"])
        seal("progress.jsonl")
        if (
            manifest(data) != ids
            or source != pin()
            or set(files) != check_files(out, plan, result, limited)
        ):
            raise ValueError("artifact or stream drift")
        if any(sha(out / name) != digest for name, digest in files.items()):
            raise ValueError("preseal mutation")
        write(
            out / "report.json",
            {
                "mode": mode,
                "verdict": result["verdict"],
                "files": files,
                "elapsed_s": perf_counter() - start,
                "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
            },
        )
        digest = sha(out / "report.json")
        verify(out, digest)
        return digest
    except BaseException as exc:
        write(out / "interrupted.json", {"error": repr(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("pin")
    for mode in ("smoke", "probe", "screen", "verify"):
        sub = commands.add_parser(mode)
        sub.add_argument("--out", type=Path, required=True)
        if mode == "verify":
            sub.add_argument("--report-sha256", required=True)
        else:
            sub.add_argument("--source-sha256", required=True)
        if mode == "screen":
            sub.add_argument("--probe", type=Path, required=True)
            sub.add_argument("--probe-sha256", required=True)
    args = parser.parse_args()
    if args.action == "pin":
        print(pin())
    elif args.action == "verify":
        print("verified", verify(args.out, args.report_sha256)["verdict"])
    else:
        digest = run(
            args.out,
            args.action,
            args.source_sha256,
            getattr(args, "probe", None),
            getattr(args, "probe_sha256", None),
        )
        print("report_sha256", digest, flush=True)


if __name__ == "__main__":
    main()
