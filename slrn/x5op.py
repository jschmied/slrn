"""I-035i. One validation-only paired operator replacement on frozen T2 fits."""

import os
import resource
import signal
import sys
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

import scipy
import torch

from . import frozen_study as fs
from . import orth_validation as val
from . import x5op_eval as ev
from . import x5op_fit as fit

FORMAL = 891842
SMOKE = 891823
WALL = 1800
ROOT = Path(__file__).resolve().parents[1]


def inputs(smoke):
    # Local smoke may use a marked exact stand-in. Never bypass a present ledger.
    if smoke and not val.o.LEDGER.exists():
        return {"planted": val.o.exact_t2()}, {"source": "planted_exact_t2"}
    models, pins = val.pinned([val.T2])
    teachers = models[val.T2]
    fs.check(
        set(teachers) == set(val.o.FIT_SEEDS) and len(teachers) == 8, "incomplete checkpoint set"
    )
    return ({k: teachers[k] for k in val.o.FIT_SEEDS[:1]} if smoke else teachers), pins


def hashes():
    paths = [Path(m.__file__) for m in (fit, ev, val, val.o, val.o.pre, val.o.mod, fs)]
    paths.extend([ROOT / "docs/plan/x5-operator-replacement.md", ROOT / "docs/exp-x5op.md"])
    return {p.name: fs.sha(p) for p in paths}


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def run(out, report, models):
    seed = report["seed"]
    smoke = report["mode"] == "smoke"
    report["fixtures"] = ev.fixtures(SMOKE)
    fs.save(out, report)
    start = perf_counter()
    actions, starts, paths, manifest = ev.splits(seed, report["paths"])
    truth = ev.independent(starts, paths)
    report.update(
        splits=manifest,
        truth_sha256=fs.digest(*truth.values()),
        exact_reference_max_abs_bound=1e-10,
        split_oracle_s=perf_counter() - start,
    )
    pending = {}
    for index, key in enumerate(models):
        opaque = ev.rng(seed, 7, index).bytes(16).hex()
        pending[opaque] = (index, key)
    fs.check(len(pending) == len(models), "packet collision")
    fs.save(out, report)
    packets = report["packets"]
    frozen = {}
    for opaque, (index, key) in sorted(pending.items()):
        then = perf_counter()
        frames = ev.masks(seed, index)
        probes = ev.rotations(ev.rng(seed, 5, index), 320, 4)
        initial = ev.rng(seed, 6, index).normal(0, 0.5, (4, 64))
        setup = perf_counter() - then
        obs, stats = ev.observe(models[key], actions, frames, probes)
        packet = {
            "observation_hash": fs.digest(*obs),
            "mask_hash": fs.digest(*frames),
            "feature_hash": fs.digest(initial),
            "setup_s": setup,
            **stats,
        }
        packets[opaque] = packet
        for array in (*obs, initial):
            array.setflags(write=False)
        audit, selected = fit.submit(
            *obs, initial, shared_s=setup + stats["query_s"] + stats["mask_s"]
        )
        packet.update(audit)
        frozen[opaque] = (frames, selected)
        fs.save(out, report)
        fs.check(rss() <= 2**31, "RSS limit")
    report["submissions_frozen"] = True
    fs.save(out, report)
    for opaque, (frames, selected) in frozen.items():
        key = pending[opaque][1]
        packet = packets[opaque]
        packet["checkpoint"] = key
        for name, model in selected.items():
            fs.check(model.info()["sha256"] == packet["fits"][name]["winner"], "submission changed")
        ev.verify(packet, models[key], frames, selected, starts, paths, truth)
        fs.save(out, report)
        fs.check(rss() <= 2**31, "RSS limit")
    report["decision"] = ev.decision(list(packets.values()), smoke)


def main(out, smoke, exposure_log):
    start = perf_counter()
    torch.set_num_threads(1)
    sources = hashes()
    then = perf_counter()
    models, pins = inputs(smoke)
    load = perf_counter() - then
    report = fs.start(
        out,
        smoke,
        exposure_log,
        study="I-035i",
        source=__file__,
        smoke_seed=SMOKE,
        formal_seed=FORMAL,
    )
    report.update(
        sources=sources,
        pins=pins,
        load_s=load,
        scipy=scipy.__version__,
        threads=torch.get_num_threads(),
        paths=16 if smoke else 512,
        packets={},
        limits={
            "fit_s": fit.SECONDS,
            "bytes": fit.BYTES,
            "check_p95": fit.LIMIT,
            "wall_s": WALL,
            "rss_bytes": 2**31,
            "truth_deg": 10,
            "gap_deg": 0.1,
            "regression_deg": 0.1,
            "separation_deg": 0.2,
        },
        budget={
            "state_bytes": 16,
            "native_op_bytes": sum(
                t.numel() * t.element_size()
                for t in next(iter(models.values())).op_enc.parameters()
            ),
            "interface_bytes": 40 * 4,
            "gauge_bytes": 25 * 4,
            "native_step_flops": (6 * 5 if "source" in pins else 64 * 6 + 6 * 128) + 16 + 28,
            "interface_flops": 64,
            "native_special": "matrix_exp4" if "source" in pins else "64 GELU and matrix_exp4",
            "gauge_flops_start_end": 56,
            "gauge_flops_action": 15,
        },
    )
    fs.save(out, report)

    def timeout(*_):
        raise TimeoutError("30 minute stop")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, WALL - (perf_counter() - start)))
    try:
        run(out, report, models)
        fs.check(rss() <= 2**31, "RSS limit")
        report["complete"] = not report["decision"]["unfinished"]
    except BaseException as exc:
        report["abort"] = repr(exc)
        report["decision"] = {
            "status": "UNFINISHED_CAP"
            if isinstance(exc, TimeoutError) or str(exc) == "RSS limit"
            else "ABORTED",
            "unfinished": True,
            "promotion": False,
        }
        report["complete"] = False
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        report.update(wall_s=perf_counter() - start, peak_rss_bytes=rss())
        fs.save(out, report)
    print(report["mode"], pins.get("source", "pinned"), report["decision"], out)


if __name__ == "__main__":
    main(**fs.args())
