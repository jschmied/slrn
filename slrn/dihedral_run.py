"""D4/S3 curriculum screen. One task, pin, sealed cost probe and seed per run."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data.c3 import LENGTHS, LONG, MAIN_CYCLES, WARM, WARM_CYCLES
from data.dihedral import LAWS, ORDERS, streams
from eval.dihedral import across, gate, screen_scores, summarize

from .c3_fit import predict
from .c3_run import SOURCES as C3_SOURCES
from .c3_run import manifest
from .dihedral import ARMS, build, mechanism, parameters
from .dihedral_fit import estimate, fit, overfit, probe_arm, reload
from .track_b_run import compare_scores, fingerprint, load, progress, sha, state, write

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    *C3_SOURCES,
    "slrn/c3_run.py",
    "data/dihedral.py",
    "eval/dihedral.py",
    "slrn/dihedral.py",
    "slrn/dihedral_fit.py",
    "slrn/dihedral_run.py",
    "docs/track-b-d4-s3.md",
    "tests/test_dihedral.py",
)
FIRST = ("Q", "C")


def pin():
    return hashlib.sha256(
        json.dumps({f: sha(ROOT / f) for f in SOURCES}, sort_keys=True).encode()
    ).hexdigest()


def protocol(mode, task):
    offset, cycles, diagnostic, test, repeats, overfit_steps, draws = {
        "smoke": (100, 2, 288, 288, 1, 5, 100),
        "probe": (200, 1, 288, 288, 5, 2000, 100),
        "screen": (300, MAIN_CYCLES, 288, 2304, 0, 0, 10000),
    }[mode]
    seed = {"D4": 831000, "S3": 832000}[task] + offset
    return {
        "mode": mode,
        "task": task,
        "seed": seed,
        "classes": 2 * ORDERS[task],
        "warm_cycles": WARM_CYCLES if mode == "screen" else 1,
        "cycles": cycles,
        "pairs": 96,
        "diagnostic": diagnostic,
        "test": test,
        "repeats": repeats,
        "overfit": overfit_steps,
        "draws": draws,
        "device": "cpu" if mode == "smoke" else "cuda",
        "lengths": list(LENGTHS + LONG),
    }


def calibration(out, k):
    z = load(out / "tiny-overfit.npz")["logits"]
    if z.shape != (len(LENGTHS), k, k):
        raise ValueError("calibration dimensions")
    good = (z.argmax(-1) == np.arange(k)) & ((z == z.max(-1, keepdims=True)).sum(-1) == 1)
    return {"hits": good.sum(1).tolist(), "per_length": k, "memorized": bool(good.all())}


def probe_receipt(path, digest, task):
    report = verify(path, digest)
    if report["mode"] != "probe" or report["task"] != task:
        raise ValueError("matching sealed probe required")
    return {
        "sha256": digest,
        "report": report,
        **{
            key: json.loads((path / (key + ".json")).read_text())
            for key in ("scores", "plan", "probe")
        },
    }


def check_probe(prior, task):
    # Reconnect the embedding to the externally printed probe report even offline.
    def digest(obj):
        return hashlib.sha256(
            (json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
        ).hexdigest()

    report = prior["report"]
    if (
        digest(report) != prior["sha256"]
        or report["mode"] != "probe"
        or report["task"] != task
        or prior["plan"]["source"] != pin()
        or prior["plan"]["protocol"] != protocol("probe", task)
    ):
        raise ValueError("probe linkage")
    for key in ("scores", "plan", "probe"):
        if report["files"][key + ".json"] != digest(prior[key]):
            raise ValueError("probe receipt")
    compare_scores(estimate(prior["probe"]), prior["scores"]["estimate"])
    return prior["scores"]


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
        arm, law, *suffix = name.split("-")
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
            fits[name][f"mechanism_{length}"] = mechanism(model.cpu(), book, panels[length], law)

    train_group(FIRST)
    for name in fits:
        evaluate(name, "diag", diag)
    decision = gate(read_diag(out, data))
    log("gate", decision=decision)
    if decision == "expand" or plan["mode"] == "smoke":
        train_group(ARMS[2:])
        for name in [*fits, "Tiny-group-budget", "Tiny-cyclic-budget"]:
            evaluate(name, "test", test)
    return fits


def recount(out, plan, data):
    result = {}
    if plan["mode"] != "screen":
        result["tiny_cyclic"] = calibration(out, plan["classes"])
        result["estimate"] = estimate(json.loads((out / "probe.json").read_text()))
    if plan["mode"] != "probe":
        if plan["mode"] == "screen":
            prior = json.loads((out / "plan.json").read_text())["probe"]
            result["tiny_cyclic"] = check_probe(prior, plan["task"])["tiny_cyclic"]
        diagnostic = read_diag(out, data)
        result["diagnostic"] = diagnostic[0]
        result["gate"] = gate(diagnostic)
        result["verdict"] = result["gate"]
        if result["gate"] == "expand" or plan["mode"] == "smoke":
            raw = {f.stem.removesuffix("-test"): load(f) for f in out.glob("*-test.npz")}
            result.update(
                screen_scores(raw, data[3], data[0], plan, result["tiny_cyclic"]["memorized"])
            )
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

    def weights(name, arm):
        values = check(name)
        model = build(arm, plan["seed"] + 1, plan["classes"])
        model.load_state_dict({k: torch.from_numpy(v) for k, v in values.items()}, strict=True)
        if fingerprint(state(model)) != fingerprint(values):
            raise ValueError("checkpoint drift")
        return values

    if plan["mode"] != "screen":
        expected.add("probe.json")
        weights("tiny-overfit-final", "Tiny")
        if check("tiny-overfit")["trace"].shape != (plan["overfit"], 2):
            raise ValueError("overfit trace")
        for arm in ARMS:
            weights(arm + "-probe-final", arm)
            raw = check(arm + "-probe")
            if set(raw) != set(map(str, plan["lengths"])) or any(
                z.shape != (192, plan["classes"]) for z in raw.values()
            ):
                raise ValueError("probe logits")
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
                final = weights(name + "-final", arm)
                if sum(x.size for x in final.values()) != parameters(arm, plan["classes"]):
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
                    weights(name + "-budget", arm)
                    check(name + "-budget-test")
                    if not 0 < limited < plan["cycles"]:
                        raise ValueError("budget checkpoint")
            initial = build(arm, plan["seed"] + 1, plan["classes"])
            if starts[0] != fingerprint(state(initial)):
                raise ValueError("initial weights")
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
    plan = protocol(report["mode"], report["task"])
    if plan != receipt["protocol"] or receipt["source"] != pin():
        raise ValueError("source or protocol drift")
    data = streams(plan)
    if receipt["manifest"] != manifest(data):
        raise ValueError("stream drift")
    result = recount(out, plan, data)
    limited = receipt["proxy_cycles"]
    if plan["mode"] == "screen" and (
        limited != receipt["probe"]["scores"]["estimate"]["proxy_cycles"]
        or receipt["probe"]["scores"]["estimate"]["proxy_step"]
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


def run(out, mode, task, source, probe=None, probe_sha=None):
    if source != pin():
        raise ValueError("source mismatch")
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("output must be outside the source tree")
    plan = protocol(mode, task)
    device = plan["device"]
    limited = 1
    prior = None
    if mode == "screen":
        if not probe or not probe_sha:
            raise ValueError("matching sealed probe required")
        prior = probe_receipt(probe, probe_sha, task)
        limited = check_probe(prior, task)["estimate"]["proxy_cycles"]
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
                "task": task,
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
    summary = commands.add_parser("compare")
    for task in ORDERS:
        summary.add_argument("--" + task.lower(), type=Path, required=True)
        summary.add_argument("--" + task.lower() + "-sha256", required=True)
    for mode in ("smoke", "probe", "screen", "verify"):
        sub = commands.add_parser(mode)
        sub.add_argument("--out", type=Path, required=True)
        if mode == "verify":
            sub.add_argument("--report-sha256", required=True)
        else:
            sub.add_argument("--task", choices=ORDERS, required=True)
            sub.add_argument("--source-sha256", required=True)
        if mode == "screen":
            sub.add_argument("--probe", type=Path, required=True)
            sub.add_argument("--probe-sha256", required=True)
    args = parser.parse_args()
    if args.action == "pin":
        print(pin())
    elif args.action == "compare":
        results = []
        for task in ORDERS:
            path = getattr(args, task.lower())
            report = verify(path, getattr(args, task.lower() + "_sha256"))
            if report["task"] != task or report["mode"] != "screen":
                raise ValueError("expected a sealed screen per task")
            results.append(json.loads((path / "scores.json").read_text()))
        print(json.dumps(across(*results)))
    elif args.action == "verify":
        print("verified", verify(args.out, args.report_sha256)["verdict"])
    else:
        digest = run(
            args.out,
            args.action,
            args.task,
            args.source_sha256,
            getattr(args, "probe", None),
            getattr(args, "probe_sha256", None),
        )
        print("report_sha256", digest, flush=True)


if __name__ == "__main__":
    main()
