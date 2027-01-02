"""Frozen square fits. Isolate a final decode/encode cycle from recurrent feedback."""

# isort: off
from . import reset_replay as rr
import numpy as np

cpu = rr.cpu
ladder = rr.ladder


def feedback(enc, read, step):
    def advance(z, a):
        h = step(z, a)
        # Reject excursions before the degree-five expansion. Never clip a row into a hit.
        ok = np.isfinite(h).all(1) & (abs(h) < 1e10).all(1)
        out = enc(read(np.where(ok[:, None], h, 0.0)))
        out[~ok] = np.nan
        return out

    return advance


def local(enc, read, step, left, action, right, unit):
    target = enc(right)
    pred = step(enc(left), action)
    fresh = read(target)
    base = read(pred)
    cycled = read(enc(base))
    old = cpu.error(base, right, unit)
    new = cpu.error(cycled, right, unit)
    gap = (base - fresh) / unit
    change = (cycled - base) / unit
    energy = float(np.mean(np.sum(gap**2, axis=1)))
    cross = float(np.mean(np.sum(gap * change, axis=1)))
    movement = float(np.mean(np.sum(change**2, axis=1)))
    after = float(np.mean(cpu.error(cycled, fresh, unit) ** 2))
    rr.check(
        np.isclose(energy + 2 * cross + movement, after, atol=1e-12, rtol=1e-9), "cycle energy"
    )
    return {
        "target_sha": rr.digest(target),
        "prediction_sha": rr.digest(pred),
        "fresh": cpu.summary(cpu.error(fresh, right, unit)),
        "fresh_cycle": cpu.summary(cpu.error(read(enc(fresh)), right, unit)),
        "plain": cpu.summary(old),
        "cycle": cpu.summary(new),
        "paired": rr.paired(old, new, 0.005),
        "displacement_mse": energy,
        "change_mse": movement,
        "cross": cross,
        "remaining_mse": after,
        "displacement_reduced": int(
            (np.linalg.norm(gap + change, axis=1) < np.linalg.norm(gap, axis=1)).sum()
        ),
    }


def analyze(view, panels, unit, api, poly, native):
    enc, _, step = api
    variants = {
        "plain": (enc, poly, step),
        "last": (enc, lambda z: poly(enc(poly(z))), step),
        "every": (enc, poly, feedback(enc, poly, step)),
    }
    scores = {k: ladder.evaluate(v, view, panels, unit) for k, v in variants.items()}
    rows = {}
    for key, (_, a, o) in panels.items():
        w = local(enc, poly, step, o[:, -2], a[:, -1], o[:, -1], unit)
        if key in ("d1", "outside1"):
            for name in variants:
                expect = w["plain" if name == "plain" else "cycle"]
                rr.check(scores[name]["panels"][key]["endpoint"] == expect, "one-step parity")
        rows[key] = w
    x, a, y, _ = ladder.train_arrays(panels)
    rows["calibration_all"] = local(enc, poly, step, x, a, y, unit)
    for name in variants:
        expect = rows["calibration_all"]["plain" if name == "plain" else "cycle"]
        rr.check(scores[name]["panels"]["train"]["restart"] == expect, "training parity")
    ev = [rows[k] for k in panels if k not in ("train", "val")]
    passes = {
        name: sum(w[name]["passed"] for w in ev) for name in ("plain", "cycle", "fresh_cycle")
    }
    return {
        "comparisons": rows,
        "scores": scores,
        "evaluation_panels": len(ev),
        "local_passes": passes,
        "local_recovery": passes["cycle"] == len(ev) and passes["plain"] < len(ev),
        "full_rescue": scores["every"]["pass"] and not scores["plain"]["pass"],
    }


if __name__ == "__main__":
    raise SystemExit(rr.run(__file__, "square-cycle", ("squareD", "squareC"), analyze))
