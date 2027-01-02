"""Square sensors. Compare decoders on identical frozen latent trajectories."""

from . import reset_replay as rr

cpu = rr.cpu
ladder = rr.ladder


def analyze(view, panels, unit, api, poly, native):
    enc, dec, step = api
    replacement = ladder.evaluate((enc, poly, step), view, panels, unit)
    zunit = cpu.unit(enc(ladder.train_arrays(panels)[0]))
    paired = {}
    for key, (_, a, o) in panels.items():
        path = rr.trajectory(enc, step, o, a)
        truth = enc(o[:, -1])
        restart = step(enc(o[:, -2]), a[:, -1])
        tol = ladder.DEPTH.get(a.shape[1], 0.01)
        row = paired[key] = {
            "path_sha": rr.digest(path),
            "free_code_gap": cpu.summary(cpu.error(path[:, -1], truth, zunit), 0.01),
            "restart_code_gap": cpu.summary(cpu.error(restart, truth, zunit), 0.01),
        }
        for mode, z, y, gate in [
            ("initial", path[:, 0], o[:, 0], 0.005),
            ("reencoded", truth, o[:, -1], 0.005),
            ("restart", restart, o[:, -1], 0.005),
            ("endpoint", path[:, -1], o[:, -1], tol),
        ]:
            old = cpu.error(dec(z), y, unit)
            new = cpu.error(poly(z), y, unit)
            row[mode] = {
                "native": cpu.summary(old, gate),
                "poly5": cpu.summary(new, gate),
                "paired": rr.paired(old, new, gate),
            }
            if mode in ("initial", "endpoint"):
                for stats, arm in [
                    (row[mode]["native"], native),
                    (row[mode]["poly5"], replacement),
                ]:
                    rr.check(stats == arm["panels"][key][mode], "shared path mismatch")
        for arm, read in [("native", dec), ("poly5", poly)]:
            ref = read(truth)
            row[arm + "_free_vs_reencoded"] = cpu.summary(
                cpu.error(read(path[:, -1]), ref, unit), tol
            )
    return {
        "poly5": replacement,
        "paired": paired,
        "full_rescue": bool(replacement["pass"] and not native["pass"]),
    }


if __name__ == "__main__":
    raise SystemExit(rr.run(__file__, "square-decoder", ("squareD", "squareC"), analyze))
