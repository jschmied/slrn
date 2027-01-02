"""I-073 disposable supervised effort check. Keep the archived runner hash intact."""

# isort: off
from . import ig_chart_fit as c
import argparse
from functools import partial
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

cpu, f, check = c.cpu, c.f, c.check
ARMS = ("supervised", "family", "inverse")

# The pinned acquire() hard-codes 80 in the solver and its iteration check.
# Exercise this adapter at 80 against the original before running at 800.


def acquire(rows, kind, *, size, target, limit=800):
    check(kind == "supervised" and size == 3 and target is not None, "small supervised only")
    attempts = []
    params = []
    initial = []
    for p, bounds in c.starts(size):
        initial.append(p.copy())
        before = time.process_time()
        out = c.minimize(
            c.objective,
            p,
            args=(rows, size, target),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": limit, "maxls": 12, "ftol": 1e-12},
        )
        elapsed = time.process_time() - before
        check(np.isfinite(out.fun) and np.isfinite(out.x).all() and out.nit <= limit, "invalid fit")
        attempts.append(
            [
                float(out.fun),
                int(out.nfev),
                int(out.nit),
                int(out.status),
                bool(out.success),
                elapsed,
            ]
        )
        params.append(out.x.copy())
    best = min(range(9), key=lambda j: attempts[j][0])
    chart = partial(c.encode, p=params[best], size=size)
    build = partial(f.fit.refit, chart, False)
    info = {"attempts": attempts, "selected": best, "starts_sha256": cpu.fs.digest(*initial)}
    return chart, [build(row) for row in rows], build, params[best].nbytes, info


def parent(index, limit=800):
    original, twisted, geometry = c.transfer.paired(cpu.SMOKE, index)
    item = {"index": index, "geometry": geometry}
    with patch.object(c, "acquire", partial(acquire, limit=limit)):
        for view, data in zip(c.VIEWS, (original, twisted), strict=True):
            bank = {}
            for arm in ARMS:
                target = c.labels(original[0]) if arm == "supervised" else None
                bank[arm] = c.evaluate(data, view, arm, 3, target)
                check(bank[arm]["edit"][1] == geometry[view]["changed"], "edit denominator")
            item[view] = bank
    return item


def work(report, save):
    report.update(parents=[], caps=f.CAPS, gates=c.r.GATES, gradient_errors=c.gradients(3))
    for index in range(report["systems"]):
        report["parents"].append(parent(index))
        save()
    with patch.object(c, "ARMS", ARMS):
        report["scores"] = c.summarize(report["parents"])
    report["both_passed"] = all(
        report["scores"][view + "/supervised"]["passed"] for view in c.VIEWS
    )
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="one disposable fixture")
    mode.add_argument("--panel", action="store_true", help="eight disposable fixtures")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = cpu.fs.start(
        args.out,
        True,
        None,
        study="ig-chart-effort",
        source=__file__,
        smoke_seed=cpu.SMOKE,
        formal_seed=None,
    )
    report.update(size=3, systems=8 if args.panel else 1, maxiter=800)
    return cpu.run(
        args.out, report, 45, [c.__file__, c.transfer.__file__, c.r.__file__, *c.r.PINS], work
    )


if __name__ == "__main__":
    raise SystemExit(main())
