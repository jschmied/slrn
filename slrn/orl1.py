"""ORL-1 S1. CPU only. See docs/plan/orl-1-run.md for the two invocations."""

import os

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import gzip
import json
import platform
import re
import resource
import signal
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import scipy
import torch

from . import frozen_study as fs
from . import orl_fit as fit
from . import orl_score as score

SMOKE, DEV, HELD = 891823, 891849, 891851
LOCK = "37a09e2e5117577b1fa6b5759baf81ecd53bd279c48a8f6ca5d1c3654b7d0d80"
CAPS = {"harness": 600, "development": 1800, "held": 1200}


def pins():
    root = Path(__file__).resolve().parents[1]
    fs.check(fs.sha(root / "docs/plan/orl-1.md") == LOCK, "design changed")
    files = [
        *sorted((root / "slrn").glob("orl*.py")),
        Path(fs.__file__),
        Path(score.mask.rdj0_fit.__file__),
        Path(score.mask.rdj0_controls.__file__),
    ]
    return {
        "design": LOCK,
        "sources": {p.name: fs.sha(p) for p in files},
        "source_bytes": {p.name: p.stat().st_size for p in files},
        "python": sys.version,
        "os": platform.platform(),
        "numpy": fs.np.__version__,
        "scipy": scipy.__version__,
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "split": {"development": [DEV, 4], "held": [HELD, 8], "smoke": [SMOKE, 4, 1]},
        "caps": CAPS,
        "grids": {
            "kernel": [[0.5, 2], [1e-6, 1e-3], 512],
            "neural": [[0.0003, 0.002], [500, 1000], 32],
            "thresholds": list(fit.learn.THRESH),
        },
    }


def reservations(path, seeds):
    rows = path.read_text().splitlines()
    result = {}
    for seed in seeds:
        matching = [line for line in rows if re.search(rf"\b{seed}\b", line)]
        fs.check(
            any(re.search(r"\bRESERVED\b", line) for line in matching)
            and not any(re.search(r"\bDRAWN\b", line) for line in matching),
            "reservation missing or already drawn",
        )
        result[str(seed)] = score.digest(matching)
    return result


def clock():
    return (time.perf_counter(), time.process_time())


def elapsed(start):
    return dict(
        zip(("wall", "cpu"), [a - b for a, b in zip(clock(), start, strict=True)], strict=True)
    )


@contextmanager
def cap(report, phase, origin):
    t = clock()

    def stop(*args):
        raise TimeoutError(phase)

    timers = ((signal.ITIMER_REAL, signal.SIGALRM), (signal.ITIMER_PROF, signal.SIGPROF))
    report["phase"] = phase
    try:
        for (kind, sig), used in zip(timers, elapsed(origin).values(), strict=True):
            signal.signal(sig, stop)
            signal.setitimer(kind, max(0.0001, min(CAPS[phase], 3600 - used)))
        yield
        if max(elapsed(t).values()) > CAPS[phase] or max(elapsed(origin).values()) > 3600:
            stop()
    finally:
        for kind, sig in timers:
            signal.setitimer(kind, 0)
        report["times"][phase] = elapsed(t)


@contextmanager
def stream(path):
    with gzip.open(path, "wt", compresslevel=1) as out:

        def write(row):
            out.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

        yield write


def projection(report):
    # All folds, examples, centers and thresholds actually run. Project only
    # missing updates (both refits upper-bounded at 1,000) and seven blocks.
    t = report["times"]
    scale = sum(
        a["seconds"] * ((1000 if a["fold"] == 4 else (500, 1000)[a["grid"] % 2]) / a["updates"] - 1)
        for a in report["attempts"]
        if a["arm"] != "kernel"
    )
    forecast = {
        "harness": max(t["harness"].values()),
        "development": max(t["development"].values()) + scale,
        "held": 8 * max(t["held"].values()),
    }
    margin = {k: v * 1.15 for k, v in forecast.items()}
    return {
        "seconds": forecast,
        "buffered": margin,
        "total": sum(margin.values()),
        "extra_updates_seconds": scale,
        "fits": all(margin[k] < v for k, v in CAPS.items()) and sum(margin.values()) < 3600,
    }


def validate_smoke(path, pin):
    fs.check(path is not None, "--smoke-report required")
    r = json.loads(path.read_text())
    fs.check(
        r["mode"] == "smoke" and r["complete"] and r["seed"] == SMOKE and r["pins"] == pin,
        "need matching smoke",
    )
    fs.check(
        len(r["attempts"]) == 51
        and all(a["complete"] for a in r["attempts"])
        and r["blocks"] == 1
        and projection(r) == r["projection"]
        and r["projection"]["fits"],
        "projection failed",
    )
    return {"sha256": fs.sha(path), "projection": r["projection"]}


def split(folder, root, stage, n, exclude=()):
    blocks = []
    manifests = []
    for i in range(n):
        batch, manifest = score.make_block(root, stage, i)
        manifests.append(manifest)
        blocks.append(batch)
    path = folder / ("sealed.json" if stage else "development.json")
    fs.save(path, manifests)
    worlds = {block[k]["world"] for block in manifests for k in score.world.CASES}
    fs.check(worlds.isdisjoint(exclude), "shared labeled world across splits")
    return blocks, {"sha256": fs.sha(path), "worlds": sorted(worlds)}


def run(out, smoke, exposure_log, smoke_report):
    origin = clock()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    pin = pins()
    audit = {}
    if smoke:
        fs.check(smoke_report is None, "smoke runs from scratch")
    else:
        audit["smoke"] = validate_smoke(smoke_report, pin)
        audit["reservations"] = reservations(exposure_log, (DEV, HELD))
    folder = out.with_name(out.name + ".d")
    fs.check(not out.exists(), "fresh output required")
    folder.mkdir(mode=0o700)
    fs.save(folder / "pins.json", {"pins": pin, "audit": audit})
    report = fs.start(
        out,
        smoke,
        exposure_log,
        study="ORL-1 development",
        source=__file__,
        smoke_seed=SMOKE,
        formal_seed=DEV,
    )
    report.update(
        pins=pin, audit=audit, times={}, blocks=0, complete=False, verdict={"status": "incomplete"}
    )

    def save():
        fs.save(out, report)

    try:
        with cap(report, "harness", origin):
            report["templates"] = score.world.preflight(score.ex.second)
            report["J0"] = score.mask.j0_controls()
            for f in "EGT":
                score.mask.build(f)
                score.ex.catalog(f)
            dev, report["development"] = split(folder, report["seed"], 0, 4)
            save()
        with cap(report, "development", origin), stream(folder / "cv.jsonl.gz") as raw:
            models = fit.fit(dev, report["seed"], smoke, folder, report, raw, save)
            del dev
            fit_cpu = report["fit_cpu"]
            score.ex.catalog.cache_clear()
            score.ex.labelings.cache_clear()
            t = time.process_time()
            fit_cpu["exact_index_bytes"] = sum(score.ex.catalog(f).nbytes for f in "EGT")
            fit_cpu["exact"] = time.process_time() - t
            score.ex.labelings.cache_clear()
            t = time.process_time()
            fit_cpu["gf2_index_bytes"] = score.ex.labelings("E").nbytes
            fit_cpu["gf2"] = time.process_time() - t
            path = folder / "freeze.json"
            fs.save(
                path,
                {
                    k: report[k]
                    for k in ("nominee", "selection", "neural", "frozen", "fit_cpu", "development")
                },
            )
            report["freeze_sha256"] = fs.sha(path)
            save()
        with cap(report, "held", origin):
            if not smoke:
                fs.check(
                    reservations(exposure_log, (HELD,))[str(HELD)]
                    == audit["reservations"][str(HELD)],
                    "held reservation changed",
                )
                fs.check(
                    max(elapsed(origin).values()) + audit["smoke"]["projection"]["buffered"]["held"]
                    < 3600,
                    "no held headroom",
                )
            held = fs.start(
                folder / "held.json",
                smoke,
                exposure_log,
                study="ORL-1 held",
                source=__file__,
                smoke_seed=SMOKE,
                formal_seed=HELD,
            )
            blocks, report["sealed"] = split(
                folder, held["seed"], 1, 1 if smoke else 8, report["development"]["worlds"]
            )
            summaries = []
            changes = []
            with (
                stream(folder / "raw.jsonl.gz") as raw,
                stream(folder / "scores.jsonl.gz") as scores,
                stream(folder / "paired.jsonl.gz") as paired,
            ):
                for block in blocks:
                    preds = {}
                    primary = {}
                    for sample in block:
                        pred, rows = score.evaluate(sample, models, fit_cpu, raw, scores)
                        preds[sample.case, sample.tag] = pred
                        if rows:
                            primary[sample.case] = rows
                    summaries.append(primary)
                    changes.append(score.contrast(block, preds, paired))
                    report["blocks"] += 1
                    save()
            report["twins"] = changes
            report["information_both_members"] = all(
                v["passed"] for group in changes for v in group.values()
            )
            report["information"] = all(
                sum(group[k + "-" + view]["gain"] for k in ("T0", "T1")) > 0
                and sum(group[k + "-" + view]["loss"] for k in ("T0", "T1")) == 0
                for group in changes
                for view in ("scalar", "duplicate", "shuffled")
            )
            verdict = score.verdict(summaries, report["nominee"], smoke)
            held.update(complete=True, blocks=len(blocks))
            fs.save(folder / "held.json", held)
            report["artifacts"] = {
                p.name: {"sha256": fs.sha(p), "bytes": p.stat().st_size} for p in folder.iterdir()
            }
        if smoke:
            report["projection"] = projection(report)
        report.update(complete=True, verdict=verdict)
    except BaseException as error:
        report["error"] = repr(error)
        if isinstance(error, ValueError):
            report["verdict"]["status"] = "invalid"
        raise
    finally:
        report["total"] = elapsed(origin)
        report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
        save()
    print(out, report.get("projection", report["verdict"]["status"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.add_mutually_exclusive_group(required=True)
    opt.add_argument("--smoke", action="store_true")
    opt.add_argument("--exposure-log", type=Path)
    parser.add_argument("--smoke-report", type=Path)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
