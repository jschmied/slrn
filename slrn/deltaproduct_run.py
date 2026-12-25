"""One independently sealed cell per task and seed, plus the four-cell decision."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data import c3
from eval.deltaproduct import final
from eval.lanes import across, diagnostic

from . import deltaproduct_reference as reference
from . import lanes_run
from .c3_fit import predict
from .c3_run import manifest
from .c4_run import arrays, digest, read, sealed
from .deltaproduct import ARMS, FIRST, SHAPES, build, resources, restore
from .deltaproduct_diagnostics import diagnostics
from .deltaproduct_fit import estimate, fit, probe_arm
from .iterations_run import ROOT, configure
from .lanes import count_replay, mechanism
from .track_b_run import compare_scores, fingerprint, progress, sha, state, write

TASKS = ("D4", "S3")
DRAFT = "a26ae6560ad27a9db683a7a28e44ac513ff1285b173e20aae6a54706f03d40b0"
FILES = (
    *lanes_run.FILES,
    "slrn/deltaproduct.py",
    "slrn/deltaproduct_fit.py",
    "slrn/deltaproduct_reference.py",
    "slrn/deltaproduct_diagnostics.py",
    "slrn/deltaproduct_run.py",
    "eval/deltaproduct.py",
    "tests/test_deltaproduct.py",
    "docs/track-b-deltaproduct.md",
    "docs/track-b-deltaproduct-run.md",
)

streams = lanes_run.streams


def protocol(mode, task, rep=None):
    if task not in TASKS:
        raise ValueError("unregistered task")
    return lanes_run.protocol(mode, task, rep)


def pin():
    hashes = {p: sha(ROOT / p) for p in FILES}
    if hashes["docs/track-b-deltaproduct.md"] != DRAFT:
        raise ValueError("registration drift")
    return digest(hashes)


def check_plan(receipt, plan):
    if (
        receipt["source"] != pin()
        or receipt["protocol"] != plan
        or receipt["protocol_sha256"] != digest(plan)
        or receipt["hardware"] != ("cpu" if plan["device"] == "cpu" else "NVIDIA GB10")
        or receipt["work"] != {a: resources(a, plan["classes"]) for a in ARMS}
    ):
        raise ValueError("source or protocol drift")


def check_probe(plan, prior, expected):
    if plan["mode"] != "screen":
        if prior is not None or expected is not None:
            raise ValueError("unexpected probe")
        return
    if not prior or not expected or digest(prior["report"]) != expected:
        raise ValueError("reviewed probe required")
    report = prior["report"]
    p = protocol("probe", plan["task"])
    if (
        report["mode"] != "probe"
        or report["verdict"] != "timing_only"
        or report["task"] != plan["task"]
        or report["rep"] is not None
        or prior["plan"]["probe"] is not None
    ):
        raise ValueError("probe linkage")
    check_plan(prior["plan"], p)
    for k in ("plan", "measurements", "scores"):
        if report["files"][k + ".json"] != digest(prior[k]):
            raise ValueError("embedded probe seal")
    compare_scores(estimate(prior["measurements"]["probe"], p), prior["scores"]["estimate"])


def probe_record(path, expected):
    if path is None or not expected:
        raise ValueError("reviewed probe required")
    report = verify(path, expected)
    return dict(
        report=report, **{k: read(path / (k + ".json")) for k in ("plan", "measurements", "scores")}
    )


def read_logits(get, arms, plan, phase):
    return {f"{a}-{law}": get(f"{a}-{law}-{phase}") for a in arms for law in plan["laws"]}


def run_fits(plan, data, save, get, log):
    book, train, diag, test = data
    rows = {}
    device = plan["device"]

    def train_group(arms):
        for arm in arms:
            for law in plan["laws"]:
                name = f"{arm}-{law}"
                log("start_fit", name=name)
                rows[name] = fit(arm, law, train, plan, save, log)

    def evaluate(phase, panels):
        for name, row in rows.items():
            arm = name.rsplit("-", 1)[0]
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            model = restore(arm, plan, get(name + "-final"), device)
            start = perf_counter()
            save(name + "-" + phase, predict(model, panels, device))
            row[phase + "_s"] = perf_counter() - start
            if device == "cuda":
                row["peak_bytes"] = max(row["peak_bytes"], torch.cuda.max_memory_allocated())
            log(phase, name=name, elapsed=row[phase + "_s"])
            del model

    train_group(FIRST)
    evaluate("diag", diag)
    gate = diagnostic(read_logits(get, FIRST, plan, "diag"), diag, book, plan)["gate"]
    log("gate", decision=gate)
    if gate == "expand" or plan["mode"] == "smoke":
        train_group(ARMS[2:])
        evaluate("test", test)
    return rows


def check_trace(get, name, size):
    raw = get(name + "-training")
    if set(raw) != {"trace"} or raw["trace"].shape != (size, 2) or (raw["trace"] < 0).any():
        raise ValueError("training trace")
    return float(raw["trace"][-1, 0])


def checked_model(get, name, arm, plan):
    model = build(arm, plan)
    if fingerprint(state(model)) != fingerprint(get(name + "-initial")):
        raise ValueError("initial weights")
    final_weights = get(name + "-final")
    model.load_state_dict({k: torch.from_numpy(a) for k, a in final_weights.items()}, strict=True)
    model.requires_grad_(False).eval()
    table = model.transitions()
    if not all(torch.isfinite(t).all() for t in (table if isinstance(table, tuple) else (table,))):
        raise ValueError("invalid operators")
    return model


def check_parity(get, arm, plan):
    name = arm + "-probe"
    checked_model(get, name, arm, plan)
    check_trace(get, name, len(c3.WARM + c3.LENGTHS))
    logits = get(name)
    if set(logits) != {
        f"{n}-{kind}" for n in plan["lengths"] for kind in ("serial", "tree", "prefix")
    }:
        raise ValueError("probe output set")
    errors = {}
    for n in plan["lengths"]:
        base = logits[f"{n}-serial"]
        for kind in ("tree", "prefix"):
            z = logits[f"{n}-{kind}"]
            if (
                z.shape != (192, plan["classes"])
                or base.shape != z.shape
                or not np.allclose(base, z, rtol=1e-3, atol=1e-3)
            ):
                raise ValueError("probe parity")
            errors[f"{n}-{kind}"] = float(abs(base - z).max())
    return errors


def check_gates(raw, model, initial, size):
    beta = raw["beta"]
    if (
        set(raw) != {"beta", "eigen"}
        or beta.shape != (size + 1, *model.U.shape)
        or (beta < 0).any()
        or (beta > 2).any()
        or not np.array_equal(raw["eigen"], 1 - beta)
        or not np.allclose(beta[0], initial.beta().detach().numpy(), atol=3e-7, rtol=0)
        or not np.allclose(beta[-1], model.beta().detach().numpy(), atol=3e-7, rtol=0)
    ):
        raise ValueError("signed step trajectory")
    return beta


def recount_fits(get, plan, data, rows, out, lanes_root):
    book, train, diag, test = data
    first = read_logits(get, FIRST, plan, "diag")
    scores = diagnostic(first, diag, book, plan)
    expanded = scores["gate"] == "expand" or plan["mode"] == "smoke"
    scores["verdict"] = scores["gate"]
    phases = {"diag": (diag, first)}
    if expanded:
        if plan["mode"] == "screen":
            scores["determinism"] = reference.check(lanes_root, out, plan, manifest(data))
        raw = read_logits(get, ARMS, plan, "test")
        phases["test"] = (test, raw)
    arms = ARMS if expanded else FIRST
    if set(rows) != {f"{a}-{law}" for a in arms for law in plan["laws"]}:
        raise ValueError("fit set")
    scores["operators"] = {}
    scores["commuting_review"] = {}
    for name, row in rows.items():
        arm, law = name.rsplit("-", 1)
        model = checked_model(get, name, arm, plan)
        if (
            row["loss"] != check_trace(get, name, len(train))
            or row["scale"] != model.scale
            or not 0 < row["fit_s"] < float("inf")
            or (plan["device"] == "cuda" and not row["peak_bytes"] > 0)
        ):
            raise ValueError("fit record")
        for phase, (panels, outputs) in phases.items():
            if name not in outputs:
                continue
            if not 0 < row[phase + "_s"] < float("inf"):
                raise ValueError("evaluation time")
            if arm == "C" and law == plan["laws"][0]:
                for n, panel in panels.items():
                    review = count_replay(model, panel, outputs[name][str(n)])
                    if review:
                        scores["commuting_review"][f"{phase}-{n}"] = review
        if arm in SHAPES:
            initial = build(arm, plan)
            gates = check_gates(get(name + "-gates"), model, initial, len(train))
            scores["operators"][name] = diagnostics(model, initial, book, law, test, gates)
            continue
        # Always include the diagnostic insertion check, even for later arms.
        for n, panel in [(32, diag[32])] + ([(512, test[512])] if expanded else []):
            scores["operators"][f"{name}-{n}"] = mechanism(model.float(), book, panel, law)
    if expanded:
        scores.update(final(raw, test, book, plan))
    if scores["commuting_review"]:
        scores["verdict"] = "review_commuting_pair"
    return scores


def recount(out, plan, data, measurements, lanes_root):
    files = {"plan.json", "progress.jsonl", "scores.json", "measurements.json"}

    def get(name):
        files.add(name + ".npz")
        return arrays(out / (name + ".npz"))

    scores = {}
    mode = plan["mode"]
    if mode != "screen":
        scores["estimate"] = estimate(measurements["probe"], plan)
        scores["parity"] = {arm: check_parity(get, arm, plan) for arm in ARMS}
    if mode != "probe":
        scores.update(recount_fits(get, plan, data, measurements["fits"], out, lanes_root))
    if mode != "screen":
        scores["verdict"] = "smoke_only" if mode == "smoke" else "timing_only"
    return scores, files


def compare_nested(a, b):
    # The transfer operator diagnostics include vectors of floating point residuals.
    if isinstance(a, list) and isinstance(b, list):
        for x, y in zip(a, b, strict=True):
            compare_nested(x, y)
    elif isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for k in a:
            compare_nested(a[k], b[k])
    else:
        compare_scores(a, b)


def verify(out, expected, probe_sha=None, lanes_root=None):
    configure("cpu")
    report = sealed(out, expected)
    receipt = read(out / "plan.json")
    plan = protocol(report["mode"], report["task"], report["rep"])
    check_plan(receipt, plan)
    check_probe(plan, receipt["probe"], probe_sha)
    data = streams(plan)
    if receipt["manifest"] != manifest(data):
        raise ValueError("stream drift")
    scores, files = recount(out, plan, data, read(out / "measurements.json"), lanes_root)
    if set(report["files"]) != files or report["verdict"] != scores["verdict"]:
        raise ValueError("artifact set or verdict")
    compare_nested(scores, read(out / "scores.json"))
    return report


def run(out, mode, task, source, rep=None, probe_dir=None, probe_sha=None, lanes_root=None):
    if source != pin():
        raise ValueError("source mismatch")
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("output must be outside source tree")
    plan = protocol(mode, task, rep)
    prior = probe_record(probe_dir, probe_sha) if mode == "screen" else None
    check_probe(plan, prior, probe_sha)
    device = plan["device"]
    configure(device)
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

    def get(name):
        return arrays(out / (name + ".npz"))

    def save(name, values):
        file = name + ".npz"
        np.savez(out / file, **values)
        if fingerprint(get(name)) != fingerprint(values):
            raise ValueError("array round trip")
        seal(file)

    try:
        log("prepare", source=source, mode=mode, task=task, rep=rep)
        data = streams(plan)
        ids = manifest(data)
        if mode == "screen":
            reference.source(lanes_root, plan, ids)
        record(
            "plan.json",
            {
                "source": source,
                "protocol": plan,
                "protocol_sha256": digest(plan),
                "work": {a: resources(a, plan["classes"]) for a in ARMS},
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
        measurements = {}
        if mode != "screen":
            measurements["probe"] = {}
            for arm in ARMS:
                log("time", arm=arm)
                measurements["probe"][arm] = probe_arm(arm, plan, data[1], data[3], save)
        if mode != "probe":
            measurements["fits"] = run_fits(plan, data, save, get, log)
        record("measurements.json", measurements)
        scores, expected = recount(out, plan, data, measurements, lanes_root)
        record("scores.json", scores)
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
                "task": task,
                "rep": rep,
                "files": files,
                "verdict": scores["verdict"],
                "elapsed_s": perf_counter() - start,
            },
        )
        report = sha(out / "report.json")
        verify(out, report, probe_sha, lanes_root)
        return report
    except BaseException as exc:
        write(out / "interrupted.json", {"error": repr(exc)})
        raise


def compare(entries, lanes_root):
    cells = {}
    probes = {}
    for path, report_sha, probe_sha in entries:
        report = verify(Path(path), report_sha, probe_sha, lanes_root)
        task, rep = report["task"], report["rep"]
        if report["mode"] != "screen" or task not in ("D4", "S3") or (task, rep) in cells:
            raise ValueError("unexpected cell")
        if probes.setdefault(task, probe_sha) != probe_sha:
            raise ValueError("inconsistent probes")
        cells[task, rep] = report["verdict"]
    return across(cells)


@torch.no_grad()
def replay(out, expected):
    """CPU arithmetic diagnostic, independent of start portability. Issues no verdict."""
    configure("cpu")
    report = sealed(out, expected)
    plan = protocol(report["mode"], report["task"], report["rep"])
    receipt = read(out / "plan.json")
    check_plan(receipt, plan)
    data = streams(plan)
    if manifest(data) != receipt["manifest"]:
        raise ValueError("stream drift")
    results = {}
    for arm in ARMS:
        for phase, panels in (("probe", data[3]), ("diag", data[2]), ("test", data[3])):
            names = [arm] if phase == "probe" else [arm + "-" + law for law in plan["laws"]]
            for name in names:
                stem = name + "-" + phase
                if stem + ".npz" not in report["files"]:
                    continue
                prefix = stem if phase == "probe" else name
                initial = arrays(out / (prefix + "-initial.npz"))
                reference = state(build(arm, plan))
                diff = {
                    k: float(abs(initial[k] - v).max())
                    for k, v in reference.items()
                    if initial[k].tobytes() != v.tobytes()
                }
                model = restore(arm, plan, arrays(out / (prefix + "-final.npz")))
                saved = arrays(out / (stem + ".npz"))
                if phase == "probe":
                    panels = {n: {"x": v["x"][:192]} for n, v in panels.items()}
                    saved = {str(n): saved[f"{n}-serial"] for n in panels}
                fresh = predict(model, panels, "cpu")
                if fresh.keys() != saved.keys():
                    raise ValueError("replay length set")
                count = changes = ties = 0
                delta = 0.0
                for k, x in fresh.items():
                    y = saved[k]
                    if x.shape != y.shape or not np.isfinite(x).all():
                        raise ValueError("replay shape")
                    count += len(x)
                    changes += int((x.argmax(1) != y.argmax(1)).sum())

                    def tied(z):
                        return (z == z.max(1, keepdims=True)).sum(1) > 1

                    ties += int((tied(x) != tied(y)).sum())
                    delta = max(delta, float(abs(x - y).max()))
                results[stem] = {
                    "start_differences": diff,
                    "predictions": count,
                    "argmax_changes": changes,
                    "tie_changes": ties,
                    "max_abs_logit": delta,
                }
    return {"diagnostic_only": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("pin")
    sub = subs.add_parser("compare")
    sub.add_argument("--lanes-root", type=Path, required=True)
    sub.add_argument(
        "--cell",
        nargs=3,
        metavar=("OUT", "REPORT_SHA", "PROBE_SHA"),
        action="append",
        required=True,
    )
    for mode in ("smoke", "probe", "screen", "verify", "replay"):
        sub = subs.add_parser(mode)
        sub.add_argument("--out", type=Path, required=True)
        if mode in ("verify", "replay"):
            sub.add_argument("--report-sha256", required=True)
        else:
            sub.add_argument("--task", choices=TASKS, required=True)
            sub.add_argument("--source-sha256", required=True)
        if mode == "screen":
            sub.add_argument("--rep", type=int, choices=(1, 2), required=True)
            sub.add_argument("--probe", type=Path, required=True)
        if mode in ("screen", "verify"):
            sub.add_argument("--lanes-root", type=Path, required=mode == "screen")
            sub.add_argument("--probe-sha256", required=mode == "screen")
    args = parser.parse_args()
    if args.action == "pin":
        print(pin())
    elif args.action == "verify":
        print(
            "verified",
            verify(args.out, args.report_sha256, args.probe_sha256, args.lanes_root)["verdict"],
        )
    elif args.action == "compare":
        print(json.dumps(compare(args.cell, args.lanes_root)))
    elif args.action == "replay":
        print(json.dumps(replay(args.out, args.report_sha256), allow_nan=False))
    else:
        print(
            "report_sha256",
            run(
                args.out,
                args.action,
                args.task,
                args.source_sha256,
                getattr(args, "rep", None),
                getattr(args, "probe", None),
                getattr(args, "probe_sha256", None),
                getattr(args, "lanes_root", None),
            ),
        )


if __name__ == "__main__":
    main()
