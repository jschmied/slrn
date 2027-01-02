"""Hidden linear D6 chart. Attribute radius errors in the simulator frame."""

# isort: off
from . import reset_replay as rr
import numpy as np

cpu = rr.cpu
ladder = rr.ladder


def norm(z):
    return np.linalg.norm(z, axis=-1)


def radial_api(view, api):
    """Privileged diagnostic only. Store decoded initial radius, never simulator state."""
    enc, dec, step = api

    def encode(o):
        z = enc(o)
        return np.column_stack([z, norm(view.inverse(dec(z)))])

    def advance(z, a):
        return np.column_stack([step(z[:, :-1], a), z[:, -1]])

    def decode(z):
        s = view.inverse(dec(z[:, :-1]))
        r = norm(s)
        rr.check((r > 1e-12).all(), "undefined correction direction")
        return view.render(s * (z[:, -1] / r)[:, None])

    return encode, decode, advance


def signed(v):
    rr.check(np.isfinite(v).all(), "invalid signed residual")
    return {
        "mean": float(v.mean()),
        "negative": int((v < 0).sum()),
        "absolute": cpu.summary(abs(v), 0.01),
    }


def decompose(pred, target):
    # ||p-s||² = (||p||-||s||)² + ||p|| ||s|| ||p_hat-s_hat||².
    a, b = norm(pred), norm(target)
    rr.check(np.all(a > 1e-12) and np.all(b > 1e-12), "undefined angle")
    radial = a - b
    direction = np.sqrt(a * b) * norm(pred / a[..., None] - target / b[..., None])
    rr.check(
        np.allclose(radial**2 + direction**2, norm(pred - target) ** 2, atol=1e-12, rtol=1e-11),
        "residual identity",
    )
    return radial, direction


def trace(view, api, states, ops, obs, path, unit):
    enc, dec, step = api
    depth = ops.shape[1]
    truth_radius = norm(states[:, 0])
    rr.check(abs(norm(states) - truth_radius[:, None]).max() < 1e-10, "not isometric")
    s = view.inverse(dec(ladder.flat(path))).reshape(states.shape)
    radial, direction = decompose(s, states)
    observed = enc(ladder.flat(obs))
    recovered = view.inverse(dec(observed)).reshape(states.shape)
    fresh = norm(recovered) - truth_radius[:, None]
    restarted = step(enc(ladder.flat(obs[:, :-1])), ladder.flat(ops))
    restarted = view.inverse(dec(restarted)).reshape(states[:, 1:].shape)
    local = norm(restarted) - norm(recovered[:, :-1])
    increments = np.diff(radial, axis=1)
    rr.check(
        np.allclose(increments.sum(1) + radial[:, 0], radial[:, -1], atol=1e-11), "telescoping"
    )
    indices = ops.argmax(axis=-1)
    by_action = {}
    for i in range(ops.shape[-1]):
        m = indices == i
        if m.any():
            by_action[i] = {"free": signed(increments[m]), "restart": signed(local[m])}
    prefixes = [
        {
            "depth": t,
            "signed": signed(radial[:, t]),
            "fresh": signed(fresh[:, t]),
            "free_minus_fresh": signed(radial[:, t] - fresh[:, t]),
            "direction_p95": cpu.summary(direction[:, t])["p95"],
        }
        for t in range(depth + 1)
    ]
    # Direction-only residual under an oracle final radius. The surrogate
    # below instead carries the radius of the initial decoded observation.
    y = s[:, -1]
    observed_end = obs[:, -1]

    def endpoint(r):
        return cpu.error(view.render(y * (r / norm(y))[:, None]), observed_end, unit)

    tol = ladder.DEPTH.get(depth, 0.01)
    oracle = endpoint(truth_radius)
    fixed = endpoint(norm(s[:, 0]))
    baseline = cpu.error(dec(path[:, -1]), observed_end, unit)
    return {
        "prefixes": prefixes,
        "action": by_action,
        "final_signed": radial[:, -1].tolist(),
        "signed_drift": (radial[:, -1] - radial[:, 0]).tolist(),
        "final_direction": direction[:, -1].tolist(),
        "oracle_endpoint": cpu.summary(oracle, tol),
        "corrected_endpoint": cpu.summary(fixed, tol),
        "change": rr.paired(baseline, fixed, tol),
    }


def analyze(view, panels, unit, api, poly, native):
    enc, _dec, step = api
    variants = {"native": api, "poly5": (enc, poly, step)}
    result = {}
    paths = {
        k: rr.trajectory(enc, step, panels[k][2], panels[k][1])
        for k in ("d1", "d4", "d16", "d64", "repeat", "inverse")
    }
    for label, model in variants.items():
        scores = native if label == "native" else ladder.evaluate(model, view, panels, unit)
        projected = ladder.evaluate(radial_api(view, model), view, panels, unit)
        traces = {}
        for key, path in paths.items():
            states, ops, obs = panels[key]
            if key == "repeat":
                rr.check(
                    (ops == ops[:, :1]).all() and np.allclose(states[:, ::4], states[:, :1]),
                    "cycle",
                )
            t = traces[key] = trace(view, model, states, ops, obs, path, unit)
            check_score(t["prefixes"][-1]["signed"]["absolute"], scores["panels"][key]["radius"])
            check_score(t["corrected_endpoint"], projected["panels"][key]["endpoint"])
            check_score(t["prefixes"][0]["signed"]["absolute"], projected["panels"][key]["radius"])
        result[label] = {"full_pass": scores["pass"], "corrected": projected, "traces": traces}
        if label == "poly5":
            result[label]["uncorrected"] = scores
    return {"path_sha": {k: rr.digest(z) for k, z in paths.items()}, "variants": result}


def check_score(left, right):
    rr.check(
        left["within"] == right["within"] and abs(left["p95"] - right["p95"]) < 1e-9,
        "radius replay",
    )


if __name__ == "__main__":
    raise SystemExit(rr.run(__file__, "hidden-radius", ("hiddenD",), analyze))
