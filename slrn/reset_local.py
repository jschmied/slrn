"""One-step residuals on the frozen square-sensor fits from I-047."""

# isort: off
from . import reset_replay as rr
import numpy as np

cpu = rr.cpu
ladder = rr.ladder


def components(read, z, delta, y, unit):
    """Expand the degree-five reader along the actual code error."""
    fresh = read(z)

    def slope(h):
        return (
            45 * (read(z + h * delta) - read(z - h * delta))
            - 9 * (read(z + 2 * h * delta) - read(z - 2 * h * delta))
            + read(z + 3 * h * delta)
            - read(z - 3 * h * delta)
        ) / (60 * h)

    tangent = slope(1.0)
    rr.check(
        np.allclose(tangent, slope(0.5), atol=1.0e-9, rtol=1.0e-9), "degree-five derivative drift"
    )
    shift = read(z + delta) - fresh
    return (fresh - y) / unit, tangent / unit, (shift - tangent) / unit


def norm(v):
    return np.linalg.norm(v, axis=1)


def sizes(v):
    e = norm(v)
    return {
        "p95": float(np.sort(e)[int(np.ceil(len(e) * 0.95)) - 1]),
        "rms": float(np.sqrt(np.mean(e**2))),
    }


def inspect(read, target, pred, y, unit, zunit):
    delta = pred - target
    direct, linear, remainder = components(read, target, delta, y, unit)
    shift = linear + remainder
    actual = (read(pred) - y) / unit
    rr.check(np.allclose(direct + shift, actual, atol=1.0e-10, rtol=1.0e-10), "vector closure")
    pieces = np.stack([direct, linear, remainder], axis=1)
    gram = np.einsum("nik,njk->ij", pieces, pieces) / len(y)
    rr.check(
        np.isclose(gram.sum(), np.mean(norm(actual) ** 2), atol=1e-12, rtol=1e-9), "energy closure"
    )
    # Match the original operation order for quantiles and .005 comparisons.
    base = cpu.error(read(target), y, unit)
    end = cpu.error(read(pred), y, unit)
    crossed = (base <= 0.005) & (end > 0.005)
    linearized = norm(direct + linear)
    other = norm(shift)
    out = {
        "fresh": cpu.summary(base),
        "restart": cpu.summary(end),
        "tangent_only": cpu.summary(linearized),
        "shift_only": cpu.summary(other),
        "code": sizes(delta / zunit),
        "linear": sizes(linear),
        "remainder": sizes(remainder),
        "gram": gram.tolist(),
        "new_misses": int(crossed.sum()),
        "rescued": int(((base > 0.005) & (end <= 0.005)).sum()),
        "linear_already_misses": int((crossed & (linearized > 0.005)).sum()),
        "remainder_crossings": int((crossed & (linearized <= 0.005)).sum()),
        "shift_exceeds_gate": int((crossed & (other > 0.005)).sum()),
        "shift_above_twice_gate": int((other > 0.010).sum()),
    }
    rr.check(
        out["fresh"]["within"] - out["new_misses"] + out["rescued"] == out["restart"]["within"],
        "miss accounting",
    )
    return out


def analyze(view, panels, unit, api, poly, native):
    enc, dec, step = api
    x, a, y, _ = ladder.train_arrays(panels)
    h = enc(x)
    zunit = cpu.unit(h)
    refit = ladder.operator(h, a, enc(y))
    rows = {}
    for key, (_, ops, obs) in panels.items():
        # Exactly I-047's final predecessor. Report all calibration pairs separately.
        left, action, right = obs[:, -2], ops[:, -1], obs[:, -1]
        rows[key] = (left, action, right)
    rows["calibration_all"] = (x, a, y)
    tests = {}
    for key, (left, action, right) in rows.items():
        code = enc(left)
        target = enc(right)
        learned = step(code, action)
        new = refit(code, action)
        before = cpu.error(poly(learned), right, unit)
        after = cpu.error(poly(new), right, unit)
        out = tests[key] = {
            "learned": inspect(poly, target, learned, right, unit, zunit),
            "refit": inspect(poly, target, new, right, unit, zunit),
            "paired": rr.paired(before, after, 0.005),
            "native_restart": cpu.summary(cpu.error(dec(learned), right, unit)),
            "target_sha": rr.digest(target),
            "prediction_sha": rr.digest(learned),
        }
        if key in ("d1", "outside1"):
            rr.check(out["native_restart"] == native["panels"][key]["endpoint"], "one-step parity")
        if key == "calibration_all":
            rr.check(
                out["native_restart"] == native["panels"]["train"]["restart"], "training parity"
            )
    evaluation = [t for k, t in tests.items() if k not in ("train", "val", "calibration_all")]
    return {
        "code_unit": zunit,
        "comparisons": tests,
        "local_passes": {
            k: sum(t[k]["restart"]["passed"] for t in evaluation) for k in ("learned", "refit")
        },
        "evaluation_panels": len(evaluation),
        "refit_rollout": ladder.evaluate((enc, poly, refit), view, panels, unit),
    }


if __name__ == "__main__":
    raise SystemExit(rr.run(__file__, "square-local", ("squareD", "squareC"), analyze))
