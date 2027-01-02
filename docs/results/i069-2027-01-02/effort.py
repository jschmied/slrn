"""Post hoc effort sensitivity on the same panel. No formal run or recalibration."""

import json
import time
from unittest.mock import patch

# isort: off
from slrn import ig_factor as f
import numpy as np
from scipy.optimize import minimize


def expanded(data, arm, starts, iterations):
    attempts = []

    def solve(fun, x0, **kw):
        kw["options"] = dict(kw["options"], maxiter=iterations)
        choices = []
        for j in range(starts // 3):
            z = x0.copy()
            if j:
                phase = np.arange(len(z)) + 1 + len(attempts)
                z += 0.35 * np.sin(phase * (j + 1))
                z = np.clip(z, *np.asarray(kw["bounds"]).T)
            result = minimize(fun, z, **kw)
            choices.append(result)
            attempts.append((float(result.fun), int(result.nfev), bool(result.success)))
        return min(choices, key=lambda a: a.fun)

    with patch.object(f.fit, "minimize", solve), patch.object(f.fit.classical, "minimize", solve):
        row = f.evaluate(data, 32, arm)
    assert len(attempts) == starts
    return {
        "train": row["train"]["within"],
        "inside": row["inside"]["within"],
        "outside": row["outside"]["within"],
        "refit_probe": row["refit"]["within"],
        "change": row["edit"]["within"],
        "other": row["untouched"]["within"],
        "long": row["prefix"][-1],
        "refit": row["independent_prefix"][-1],
        "edited": row["edit_prefix"][-1],
        "fit_s": row["fit_s"],
        "attempts": attempts,
    }


def probe():
    begin = time.process_time()
    parents = []
    for i in range(16):
        data = f.fixture(891903, i)
        parents.append(
            {
                arm: {
                    f"{n}x{limit}": expanded(data, arm, n, limit)
                    for n in (3, 9)
                    for limit in (80, 240)
                }
                for arm in ("classical", "neural", "cubic")
            }
        )
    return {"parents": parents, "cpu_s": time.process_time() - begin}


if __name__ == "__main__":
    print(json.dumps(probe(), allow_nan=False))
