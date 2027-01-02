"""Identify a quadratic invariant on hiddenD from paired observations alone."""

# isort: off
from . import reset_replay as rr
import numpy as np


class Unidentified(ValueError):
    """No unique positive metric on the supplied observation pairs."""


def quadratic(x):
    u, v = x.T
    return np.column_stack((u * u, 2 * u * v, v * v))


def fit(left, right):
    if left.ndim != 2 or left.shape != right.shape or left.shape[1] != 2 or len(left) < 3:
        raise Unidentified("pair dimensions")
    diff = quadratic(left) - quadratic(right)
    if not np.isfinite(diff).all():
        raise Unidentified("nonfinite data")
    _, s, vt = np.linalg.svd(diff, full_matrices=False)
    if s[0] <= 1e-12 or s[1] <= s[0] * 1e-8 or s[2] > s[0] * 1e-10:
        raise Unidentified("expected a one-dimensional null space")
    a, b, c = vt[-1]
    matrix = np.array([[a, b], [b, c]])
    if abs(a + c) < 1e-12:
        raise Unidentified("zero trace")
    matrix *= 2 / (a + c)
    if np.linalg.eigvalsh(matrix)[0] < 1e-8:
        raise Unidentified("indefinite or singular")
    error = np.max(abs(length(left, matrix) - length(right, matrix)))
    if error > 1e-9:
        raise Unidentified("invariance residual")
    return matrix, {"singular": s.tolist(), "metric": matrix.tolist(), "max_residual": float(error)}


def length(obs, matrix):
    return np.sqrt(np.einsum("ni,ij,nj->n", obs, matrix, obs))


def scale(obs, r, matrix):
    size = length(obs, matrix)
    if not np.all(np.isfinite(size) & (size > 1e-12)):
        raise ValueError("undefined radial projection")
    return obs * (r / size)[:, None]


def anchored(api, matrix):
    """No coordinate frame or dataset in the inference closure."""
    enc, dec, step = api
    m = matrix.copy()
    m.setflags(write=False)

    def initialize(obs):
        z = enc(obs)
        return np.column_stack([z, length(dec(z), m)])

    def advance(z, action):
        return np.column_stack([step(z[:, :-1], action), z[:, -1]])

    def output(z):
        return scale(dec(z[:, :-1]), z[:, -1], m)

    return initialize, output, advance


def controls(x, y, m):
    # Fixed non-orthogonal mixing. Do not recover or query the original frame.
    a = np.array([[1.25, -0.375], [0.25, 0.875]])
    alt, _ = fit(x @ a, y @ a)
    transported = a @ alt @ a.T
    transported *= 2 / np.trace(transported)
    rr.check(np.allclose(transported, m, atol=1.0e-10, rtol=0), "change of frame")
    # Use mismatched radii here so identity would fail.
    p = np.roll(y, 1, axis=0)
    left = scale(p, length(x, m), m)
    right = scale(p @ a, length(x @ a, alt), alt)
    delta = float(np.max(abs(left @ a - right)))
    rr.check(delta < 1e-9 and np.max(abs(p - left)) > 1.0e-4, "projection equivariance")
    other, _ = fit(y[::-1], x[::-1])
    rr.check(np.allclose(m, other, atol=1.0e-10, rtol=0), "pair symmetry")
    split, _ = fit(x[: len(x) // 2], y[: len(y) // 2])
    rr.check(np.allclose(m, split, atol=1.0e-10, rtol=0), "half calibration")
    refusals = {}
    for name, b in [("shifted", p), ("identity", x)]:
        try:
            fit(x, b)
        except Unidentified as e:
            refusals[name] = str(e)
        else:
            raise ValueError("negative control identified")
    return {"frame_max": delta, "half_max": float(np.max(abs(m - split))), "refused": refusals}


def prepare(observed, api, poly):
    # Copy only adjacent observation pairs. No actions, labels, validation
    # arrays, prior receipt scores or renderer enter fit or model construction.
    x = np.ascontiguousarray(observed[:, :-1]).reshape(-1, 2).copy()
    y = np.ascontiguousarray(observed[:, 1:]).reshape(-1, 2).copy()
    matrix, stats = fit(x, y)
    stats.update(pair_sha=rr.digest(x, y), controls=controls(x, y, matrix))
    second = x.T @ x / len(x)
    whitening = np.linalg.inv(second)
    whitening *= 2 / np.trace(whitening)
    matrices = {"estimated": matrix, "euclidean": np.eye(2), "whitened": whitening}
    enc, _, step = api
    frozen = {}
    for label, model in [("native", api), ("poly5", (enc, poly, step))]:
        frozen[label] = {
            "plain": model,
            **{name: anchored(model, m) for name, m in matrices.items()},
        }
    stats["whitened"] = whitening.tolist()
    return frozen, stats


def analyze(view, panels, unit, api, poly, native):
    frozen, stats = prepare(panels["train"][2], api, poly)
    result = {}
    for label, variants in frozen.items():
        scores = {
            name: rr.ladder.evaluate(model, view, panels, unit) for name, model in variants.items()
        }
        before = scores["plain"]
        if label == "native":
            rr.check(all(before[k] == native[k] for k in before), "native drift")
        changes = {}
        for key in ("d1", "d4", "d16", "d64", "repeat", "inverse"):
            _, a, o = panels[key]
            plain = variants["plain"]
            base = rr.trajectory(plain[0], plain[2], o, a)
            old = rr.cpu.error(plain[1](base[:, -1]), o[:, -1], unit)
            changes[key] = {}
            for name, (enc, dec, step) in variants.items():
                if name == "plain":
                    continue
                path = rr.trajectory(enc, step, o, a)
                rr.check(
                    path.shape[-1] == base.shape[-1] + 1
                    and np.array_equal(path[:, :, :-1], base)
                    and (path[:, :, -1] == path[:, 0:1, -1]).all(),
                    "latent path or scalar drift",
                )
                new = rr.cpu.error(dec(path[:, -1]), o[:, -1], unit)
                tol = rr.ladder.DEPTH.get(a.shape[1], 0.01)
                rr.check(
                    rr.cpu.summary(new, tol) == scores[name]["panels"][key]["endpoint"],
                    "endpoint parity",
                )
                changes[key][name] = rr.paired(old, new, tol)
        result[label] = {
            "scores": scores,
            "changes": changes,
            "full_rescue": bool(scores["estimated"]["pass"] and not before["pass"]),
        }
    return {"identification": stats, "variants": result}


if __name__ == "__main__":
    raise SystemExit(rr.run(__file__, "hidden-metric", ("hiddenD",), analyze))
