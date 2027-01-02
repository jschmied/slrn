"""X5-G1 paired development screen. A formal invocation consumes both worlds once."""

import fcntl
import os
import re
import resource
import signal
import sys
import time
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[key] = "1"

import numpy as np
import scipy
import torch

from . import frozen_study as fs
from . import x5g1_fit as fit
from . import x5g1_score as score
from . import x5g1_world as w

WORLDS = (891839, 891841)
SMOKE = 891823
ROOT = Path(__file__).resolve().parents[1]
G0 = "95f77ddd9e9b701a580b5162994eadcfb1c638325fa97dca02e7251b0732481b"


def claim(out, ledger, seeds, digest):
    fs.check(out.parent.is_dir() and not out.exists(), "new output required")
    fs.check(ledger is not None and ledger.is_file(), "exposure ledger required")
    fs.check(len(set(seeds)) == 2 and SMOKE not in seeds, "two independent reservations")
    with ledger.open("r+") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        lines = log.readlines()
        for seed in seeds:
            rows = [s for s in lines if re.search(rf"\b{seed}\b", s)]
            fs.check(any(re.search(r"\bRESERVED\b", s) for s in rows), "missing reservation")
            fs.check(not any(re.search(r"\bDRAWN\b", s) for s in rows), "already drawn")
        out.touch(exist_ok=False)
        log.seek(0, 2)
        stamp = time.strftime("%Y-%m-%d %H:%M")
        log.write(
            "\n"
            + "".join(
                f"- {stamp} {s} DRAWN once by X5-G1 ({digest[:16]}) -> {out}\n" for s in seeds
            )
        )
        log.flush()
        os.fsync(log.fileno())


def freeze(out, smoke, exposure_log):
    fs.check(fs.sha(ROOT / "docs/results/x5g0-2026-12-31/study.json") == G0, "G0 record changed")
    files = [Path(p) for p in (__file__, w.__file__, fit.__file__, score.__file__, fs.__file__)]
    files.extend([ROOT / "docs/plan/x5-g1-affine.md", ROOT / "docs/exp-x5g1.md"])
    sources = {p.name: fs.sha(p) for p in files}
    seeds = (SMOKE,) if smoke else WORLDS
    report = {
        "study": "I-035h",
        "mode": "rotation_smoke" if smoke else "formal",
        "seeds": seeds,
        "complete": False,
        "sources": sources,
        "g0": G0,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "threads": torch.get_num_threads(),
        "paths": 8 if smoke else 128,
        "gates": {
            "truth": score.TRUTH,
            "fidelity": score.FIDELITY,
            "controls": score.CONTROL,
            "check": fit.CHECK,
            "cutoff": fit.CUTOFF,
            "condition": fit.CONDITION,
            "seconds": fit.SECONDS,
            "bytes": fit.BYTES,
            "wall_s": 2400,
        },
        "required_teachers": 1 if smoke else 4,
        "required_packets": 2 if smoke else 8,
        "teachers": [],
        "packets": {},
    }
    if smoke:
        fs.check(exposure_log is None, "smoke cannot consume seeds")
        out.touch(exist_ok=False)
    else:
        claim(out, exposure_log, seeds, sources["x5g1.py"])
    fs.save(out, report)
    return report


def run(out, report):
    smoke = report["mode"] == "rotation_smoke"
    tasks = ("rotation",) if smoke else ("rotation", "affine")
    report["fixtures"] = score.fixtures(SMOKE)
    worlds = {seed: w.generate(seed, report["paths"]) for seed in report["seeds"]}
    report["worlds"] = {s: world.manifest for s, world in worlds.items()}
    digests = [v for world in worlds.values() for v in world.manifest["splits"].values()]
    fs.check(len(digests) == len(set(digests)), "duplicate split")
    fs.save(out, report)
    truths = {}
    for seed, world in worlds.items():
        for task in tasks:
            truths[seed, task] = w.check_truth(task, world.panels)
    report["oracle_checked"] = True
    fs.save(out, report)
    pending = {}
    teachers = report["teachers"]
    for seed, world in worlds.items():
        for i, task in enumerate(tasks):
            start = perf_counter()
            native = w.teacher(world, task, w.rng(seed, 10 + i))
            row = {
                "world": seed,
                "task": task,
                "train_rows": 2048,
                "acquisition_s": perf_counter() - start,
                "model": native.info(),
            }
            start = perf_counter()
            row.update(score.eligibility(world, task, native))
            row["eligibility_s"] = perf_counter() - start
            teachers.append(row)
            fs.save(out, report)
            for j, gauge in enumerate(world.frames):
                index = 2 * i + j
                key = w.rng(seed, 20 + index).bytes(16).hex()
                scratch = int(w.rng(seed, 30 + index).integers(2**63 - 1))
                pending[key] = (seed, task, gauge, native, scratch)
    fs.check(
        len(teachers) == report["required_teachers"] and len(pending) == report["required_packets"],
        "incomplete denominator",
    )
    if not all(t["eligible"] for t in teachers):
        report["decision"] = {"status": "STOP_INELIGIBLE_TEACHER", "promotion": False}
        return
    packets = report["packets"]
    frozen = {}
    for key, (seed, task, gauge, native, scratch) in sorted(pending.items()):
        world = worlds[seed]
        start = perf_counter()
        q = world.frames["orthogonal"]
        change = world.frames[gauge] @ q.T
        model = native if gauge == "orthogonal" else w.conjugate(native, change)
        obs = w.observe(world, gauge, model)
        packet = {
            "calibration_s": perf_counter() - start,
            "queries": 384,
            "observations": fs.digest(*obs),
            "model": model.info(),
            "scratch_seed": scratch,
        }
        packets[key] = packet
        fits, programs = fit.submit(*obs, scratch)
        packet["fits"] = fits
        frozen[key] = (model, programs)
        fs.save(out, report)
    report["submissions_frozen"] = True
    fs.save(out, report)
    for key, (model, programs) in frozen.items():
        seed, task, gauge, _, _ = pending[key]
        packet = packets[key]
        packet.update(world=seed, task=task, gauge=gauge)
        score.score_packet(worlds[seed], gauge, model, truths[seed, task], programs, packet)
        fs.save(out, report)
    report["decision"] = score.decision(list(packets.values()))


def main(out, smoke, exposure_log):
    start = perf_counter()
    torch.set_num_threads(1)
    report = freeze(out, smoke, exposure_log)

    def timeout(*_):
        raise TimeoutError("40 minute stop")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(2400)
    try:
        run(out, report)
        report["complete"] = not report["decision"].get("unfinished", False)
    except BaseException as e:
        report["abort"] = repr(e)
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        report["wall_s"] = perf_counter() - start
        report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
        fs.save(out, report)
    print(report["mode"], report["decision"], out)


if __name__ == "__main__":
    main(**fs.args())
