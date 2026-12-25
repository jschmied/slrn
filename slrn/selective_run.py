"""Selective matrix memory. Sealed CPU fixture, timing probe and independent seed slots."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data.c4 import LAWS
from data.selective import streams
from eval.c4 import diagnostic
from eval.selective import render_summary, score

from .c4_run import arrays, check_fit, digest, read, sealed
from .iterations_run import ROOT, configure
from .lanes_run import FILES as BASE
from .lanes_run import compare_nested
from .selective import ARMS, PATHS, Selective, address_stats
from .selective_fit import fit, inputs, predict, probe, project, restore
from .track_b_run import fingerprint, progress, sha, state, write

DRAFT = "7c4d758a0fd45682e94f685525d54de419df2bb8394a66b3ce96564f11148885"
FILES = (
    *BASE,
    "data/selective.py",
    "eval/selective.py",
    "slrn/selective.py",
    "slrn/selective_fit.py",
    "slrn/selective_run.py",
    "tests/test_selective.py",
    "docs/track-b-selective.md",
    "docs/track-b-selective-run.md",
)


def pin():
    hashes = {p: sha(ROOT / p) for p in FILES}
    if hashes["docs/track-b-selective.md"] != DRAFT:
        raise ValueError("registration drift")
    return digest(hashes)


def protocol(mode, rep=None):
    if mode == "screen":
        if type(rep) != int or rep not in (1, 2):
            raise ValueError("screen seed slot")
        cfg = (839200 + 100 * rep, 192, 100, 50, 256, 1024, 0, 10000)
    else:
        if rep is not None:
            raise ValueError("unexpected seed slot")
        cfg = {
            "smoke": (839100, 12, 1, 1, 12, 12, 1, 100),
            "probe": (839200, 192, 1, 1, 192, 192, 5, 0),
        }[mode]
    seed, batch, warm, main, diag, count, repeats, draws = cfg
    return {
        "mode": mode,
        "rep": rep,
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


def triples(data):
    _, train, diag, final = data
    return {
        name: np.concatenate([p["keys"] for p in panels if p["keys"].shape[1] == 3])
        for name, panels in (
            ("train", train),
            ("diagnostic", diag.values()),
            ("final", final.values()),
        )
    }


def manifest(data):
    book, train, diag, final = data
    coverage = {}
    for name, keys in triples(data).items():
        i, j = np.triu_indices(3, k=1)
        pairs = 24 * np.minimum(keys[:, i], keys[:, j]) + np.maximum(keys[:, i], keys[:, j])
        coverage[name] = {
            "keys": np.bincount(keys.ravel(), minlength=24).tolist(),
            "pairs": np.bincount(pairs.ravel(), minlength=576).reshape(24, 24).tolist(),
            "triples": len(np.unique(np.sort(keys, axis=1), axis=0)),
        }
    return {
        "book": {k: v.tolist() for k, v in book.items()},
        "triple_coverage": coverage,
        "train": [fingerprint(p) for p in train],
        "diag": {k: fingerprint(p) for k, p in diag.items()},
        "final": {k: fingerprint(p) for k, p in final.items()},
        "per_fit": {
            "updates": len(train),
            "queries": sum(p["keys"].size for p in train),
            "ops": sum(p["ops"].size for p in train),
            "histories": sum(len(p["keys"]) for p in train),
        },
    }


def check_plan(receipt, plan):
    if (
        receipt["source"] != pin()
        or receipt["protocol"] != plan
        or receipt["protocol_sha256"] != digest(plan)
        or receipt["hardware"] != ("cpu" if plan["device"] == "cpu" else "NVIDIA GB10")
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
    p = protocol("probe")
    if (
        report["mode"] != "probe"
        or report["verdict"] != "timing_only"
        or report["rep"] is not None
        or prior["plan"]["probe"] is not None
    ):
        raise ValueError("probe linkage")
    check_plan(prior["plan"], p)
    for k in ("plan", "measurements", "scores"):
        if report["files"][k + ".json"] != digest(prior[k]):
            raise ValueError("embedded probe seal")
    compare_nested(project(prior["measurements"]["probe"], p), prior["scores"]["projection"])


def probe_record(path, expected):
    if path is None or not expected:
        raise ValueError("reviewed probe required")
    report = verify(path, expected)
    return dict(
        report=report, **{k: read(path / (k + ".json")) for k in ("plan", "measurements", "scores")}
    )


def run_fits(plan, data, save, get, log):
    _, train, diag, final = data

    def model(arm, law):
        return restore(arm, plan, get(f"{arm}-{law}-final"))

    stats = {}
    for arm in ARMS:
        for law in LAWS:
            stats[f"{arm}-{law}"] = fit(arm, law, train, plan, save, log)
    z = predict(model("C", "cyclic"), diag, plan, diag=True)
    save("diagnostic", z)
    ok = diagnostic(diag, z)["pass"]
    log("gate", passed=ok, forced_fixture=plan["mode"] == "smoke")
    if ok or plan["mode"] == "smoke":
        for arm in ARMS:
            for law in LAWS:
                name = f"{arm}-{law}"
                log("evaluate", name=name)
                if plan["device"] == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                tick = perf_counter()
                pred = predict(model(arm, law), final, plan)
                stats[name]["test_s"] = perf_counter() - tick
                stats[name]["test_peak"] = (
                    torch.cuda.max_memory_allocated() if plan["device"] == "cuda" else None
                )
                save(name + "-test", pred)
                del pred
    return stats


def recount(out, plan, data, measurements):
    files = {"plan.json", "progress.jsonl", "scores.json", "measurements.json"}

    def get(name):
        files.add(name + ".npz")
        return arrays(out / (name + ".npz"))

    scores = {}
    mode = plan["mode"]
    if mode != "screen":
        scores["projection"] = project(measurements["probe"], plan)
        if mode == "probe":
            return {**scores, "verdict": "timing_only"}, files
    stats = measurements["fits"]
    if set(stats) != {f"{a}-{l}" for a in ARMS for l in LAWS}:
        raise ValueError("fit set")
    cpu = {**plan, "device": "cpu"}
    _, train, diag, final = data
    scores["diagnostic"] = diagnostic(diag, get("diagnostic"))
    expanded = scores["diagnostic"]["pass"] or mode == "smoke"
    groups = triples(data)
    if not expanded:
        del groups["final"]
    scores["addresses"] = {}
    for arm in ARMS:
        starts = []
        for law in LAWS:
            name = f"{arm}-{law}"
            row = stats[name]
            starts.append(check_fit(out, arm, law, plan, len(train), row, files))
            if expanded and not 0 < row["test_s"] < float("inf"):
                raise ValueError("evaluation time")
            if plan["device"] == "cuda" and any(
                type(row[k]) is not int or row[k] <= 0
                for k in (("peak_bytes", "test_peak") if expanded else ("peak_bytes",))
            ):
                raise ValueError("peak bytes")
            model = restore(arm, cpu, get(name + "-final"))
            scores["addresses"][name] = address_stats(model, groups)
        if starts[0] != starts[1]:
            raise ValueError("unpaired starts")
    if expanded:
        scores.update(score(final, lambda name: get(name + "-test"), plan))
        if scores["violations"]:
            model = restore("C", cpu, get("C-group-final")).double()
            review = {}
            for name, indices in scores["violations"].items():
                key, path = name.split(".")
                p = final[key]
                idx = np.array(indices)
                ix = np.r_[idx, idx + len(p["keys"]) // 2]
                subset = {k: x[ix] for k, x in p.items()}
                review[name] = model.review(
                    inputs(subset, "cpu"), torch.from_numpy(subset["site"]), idx, path == "forced"
                )
            scores["commuting_review"] = review
    else:
        scores["verdict"] = "diagnose_positive_control"
    if mode == "smoke":
        scores["fixture_outcome"] = scores["verdict"]
        scores["verdict"] = "smoke_only"
    return scores, files


def verify(out, expected, probe_sha=None):
    configure("cpu")
    report = sealed(out, expected)
    receipt = read(out / "plan.json")
    plan = protocol(report["mode"], report["rep"])
    check_plan(receipt, plan)
    check_probe(plan, receipt["probe"], probe_sha)
    data = streams(plan)
    if receipt["manifest"] != manifest(data):
        raise ValueError("stream drift")
    scores, files = recount(out, plan, data, read(out / "measurements.json"))
    if "summary" in scores:
        files.add("summary.md")
        if (out / "summary.md").read_text() != render_summary(scores, plan):
            raise ValueError("summary drift")
    if set(report["files"]) != files or report["verdict"] != scores["verdict"]:
        raise ValueError("artifact set or verdict")
    compare_nested(scores, read(out / "scores.json"))
    return report


def run(out, mode, source, rep=None, probe_dir=None, probe_sha=None):
    if source != pin():
        raise ValueError("source mismatch")
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("output must be outside source tree")
    plan = protocol(mode, rep)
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
        log("prepare", source=source, mode=mode, rep=rep)
        data = streams(plan)
        ids = manifest(data)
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
        measurements = {}
        if mode != "screen":
            measurements["probe"] = {}
            for arm in ARMS:
                log("time", arm=arm)
                measurements["probe"][arm] = probe(arm, plan, data[1], data[3])
        if mode != "probe":
            measurements["fits"] = run_fits(plan, data, save, get, log)
        record("measurements.json", measurements)
        scores, expected = recount(out, plan, data, measurements)
        if "summary" in scores:
            expected.add("summary.md")
            (out / "summary.md").write_text(render_summary(scores, plan))
            seal("summary.md")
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
                "rep": rep,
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


def compare(entries):
    cells = {}
    probes = set()
    for path, report_sha, probe_sha in entries:
        report = verify(Path(path), report_sha, probe_sha)
        slot = report["rep"]
        if report["mode"] != "screen" or slot in cells:
            raise ValueError("unexpected seed")
        probes.add(probe_sha)
        cells[slot] = report["verdict"]
    if set(cells) != {1, 2} or len(probes) != 1:
        raise ValueError("both seeds with the same probe required")
    return {"seeds": cells, "both_pass": all(v == "functional_pass" for v in cells.values())}


@torch.no_grad()
def replay(out, expected):
    """Report arithmetic drift without overriding the registered recount."""
    configure("cpu")
    report = sealed(out, expected)
    plan = protocol(report["mode"], report["rep"])
    if plan["mode"] == "probe":
        raise ValueError("no fitted replay")
    receipt = read(out / "plan.json")
    check_plan(receipt, plan)
    data = streams(plan)
    if manifest(data) != receipt["manifest"]:
        raise ValueError("stream drift")
    plan = {**plan, "device": "cpu"}
    result = {}
    for arm in ARMS:
        reference = state(Selective(arm, plan["seed"] + 1))
        for law in LAWS:
            name = f"{arm}-{law}"
            initial = arrays(out / f"{name}-initial.npz")
            result[name] = {
                "start_differences": {
                    k: float(abs(initial[k] - v).max())
                    for k, v in reference.items()
                    if initial[k].tobytes() != v.tobytes()
                }
            }
            model = restore(arm, plan, arrays(out / f"{name}-final.npz"))
            for diagnostic_phase in (True, False):
                file = "diagnostic.npz" if diagnostic_phase else name + "-test.npz"
                if (diagnostic_phase and name != "C-cyclic") or file not in report["files"]:
                    continue
                saved = arrays(out / file)
                panels = data[2 if diagnostic_phase else 3]
                fresh = predict(model, panels, plan, diag=diagnostic_phase)
                if fresh.keys() != saved.keys():
                    raise ValueError("panel set")
                for path in ("diagnostic",) if diagnostic_phase else PATHS:
                    count = changes = ties = 0
                    delta = 0.0
                    examples = []
                    for key in panels:
                        k = key if diagnostic_phase else key + "." + path
                        x, y = fresh[k], saved[k]
                        if x.shape != y.shape or not np.isfinite(x).all():
                            raise ValueError("replay shape")

                        def tied(z):
                            return (z == z.max(-1, keepdims=True)).sum(-1) > 1

                        diff = x.argmax(-1) != y.argmax(-1)
                        tie = tied(x) != tied(y)
                        count += diff.size
                        changes += int(diff.sum())
                        ties += int(tie.sum())
                        delta = max(delta, float(abs(x - y).max()))
                        for i, j in np.argwhere(diff | tie)[: max(0, 10 - len(examples))]:
                            examples.append([k, int(i), int(j)])
                    result[name][path] = {
                        "predictions": count,
                        "argmax_changes": changes,
                        "tie_changes": ties,
                        "max_abs_logit": delta,
                        "examples": examples,
                    }
    return {"diagnostic_only": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("pin")
    sub = subs.add_parser("compare")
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
            sub.add_argument("--source-sha256", required=True)
        if mode == "screen":
            sub.add_argument("--rep", type=int, choices=(1, 2), required=True)
            sub.add_argument("--probe", type=Path, required=True)
        if mode in ("screen", "verify"):
            sub.add_argument("--probe-sha256", required=mode == "screen")
    args = parser.parse_args()
    if args.action == "pin":
        print(pin())
    elif args.action == "verify":
        print("verified", verify(args.out, args.report_sha256, args.probe_sha256)["verdict"])
    elif args.action == "compare":
        print(json.dumps(compare(args.cell)))
    elif args.action == "replay":
        print(json.dumps(replay(args.out, args.report_sha256), allow_nan=False))
    else:
        print(
            "report_sha256",
            run(
                args.out,
                args.action,
                args.source_sha256,
                getattr(args, "rep", None),
                getattr(args, "probe", None),
                getattr(args, "probe_sha256", None),
            ),
        )


if __name__ == "__main__":
    main()
