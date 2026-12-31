"""X5-G1 blind submissions. Only observed float64 arrays and scratch randomness enter."""

import base64
import hashlib
import signal
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

CHECK = 0.001
CUTOFF = 1e-10
CONDITION = 1e6
SECONDS = 30
BYTES = 2048
RANKS = (1, 2, 3)
WIDTHS = (1, 3, 6, 10)
KINDS = ("teacher", "factor", "affine", "linear", "additive", "sparse", "rule")


def aug(x):
    return np.concatenate((x, np.ones_like(x[..., :1])), axis=-1)


def poly(z):
    x, y = z.T
    xx, xy, yy = x * x, x * y, y * y
    return np.column_stack((np.ones_like(x), x, y, xx, xy, yy, xx * x, xx * y, xy * y, yy * y))


def cross(p, h):
    return (p[:, :, None] * h[:, None, :]).reshape(len(h), -1)


def features(z, w):
    return aug(np.tanh(aug(z) @ w))


@dataclass(frozen=True)
class Program:
    kind: str
    arrays: tuple

    def __post_init__(self):
        for a in self.arrays:
            if a.dtype not in (np.float64, np.uint8) or not np.isfinite(a).all():
                raise ValueError("invalid coefficient")
            a.setflags(write=False)

    def binary(self):
        blob = bytes([KINDS.index(self.kind), len(self.arrays)])
        for a in self.arrays:
            index = a.dtype == np.uint8
            blob += (
                bytes([int(index), a.ndim, *a.shape])
                + a.astype("u1" if index else "<f8", copy=False).tobytes()
            )
        return blob

    def info(self):
        b = self.binary()
        return {
            "kind": self.kind,
            "bytes": len(b),
            "sha256": hashlib.sha256(b).hexdigest(),
            "binary_b64": base64.b64encode(b).decode(),
            "state_bytes": 16,
            "flops": self.flops(),
            "tanh": 32 if self.kind == "teacher" else 0,
        }

    def step(self, z, h):
        a = self.arrays
        if self.kind == "teacher":
            delta = cross(features(z, a[0]), aug(h)) @ a[1]
        elif self.kind == "additive":
            delta = aug(np.column_stack((h, z))) @ a[0]
        else:
            p = poly(z)
            state = h if self.kind == "linear" else aug(h)
            if self.kind == "sparse":
                d = cross(p, state)
                delta = np.column_stack((d[:, a[0]] @ a[1], d[:, a[2]] @ a[3]))
            elif self.kind == "rule":
                d = cross(p, state)
                delta = np.column_stack([d[:, : len(w)] @ w for w in a])
            else:
                op = p @ a[0]
                if self.kind == "factor":
                    op = op @ a[1]
                delta = (state[:, None, :] @ op.reshape(len(h), state.shape[1], 2))[:, 0]
        return h + delta

    def flops(self):
        # Scalar adds and multiplies including ones, residual adds and full dictionary.
        a = self.arrays
        if self.kind == "teacher":
            return 32 * 5 + 99 + 2 * 197 + 2
        if self.kind == "additive":
            return 2 * 9 + 2
        if self.kind in ("rule", "sparse"):
            return 7 + 30 + sum(2 * w.size - 1 for w in a if w.dtype == np.float64) + 2
        if self.kind == "factor":
            r = a[0].shape[1]
            return 7 + 19 * r + (2 * r - 1) * 6 + 10 + 2
        k = a[0].shape[1]
        return 7 + 19 * k + 2 * (k - 1) + 2


def ls(d, t):
    return np.linalg.lstsq(d, t, rcond=CUTOFF)[0]


def truncated(w, r):
    u, s, v = np.linalg.svd(w, full_matrices=False)
    return Program("factor", (u[:, :r] * s[:r], v[:r]))


def diagnostics(d):
    s = np.linalg.svd(d, compute_uv=False)
    rank = int((s > CUTOFF * s[0]).sum())
    cond = float(s[0] / s[-1]) if s[-1] > 0 else None
    return {
        "rank": rank,
        "condition": cond,
        "valid": rank == d.shape[1] and cond is not None and cond <= CONDITION,
    }


def objective(theta, d, t, r):
    left = theta[: 10 * r].reshape(10, r)
    right = theta[10 * r :].reshape(r, 6)
    err = d @ (left @ right).reshape(30, 2) - t
    g = (2 * d.T @ err).reshape(10, 6)
    return np.sum(err**2), np.concatenate(((g @ right.T).ravel(), (left.T @ g).ravel()))


def omp(d, t):
    residual = t.copy()
    norm = np.linalg.norm(d, axis=0)
    chosen = [[], []]
    for _ in range(10):
        arrays = []
        for j, idx in enumerate(chosen):
            score = np.abs(d.T @ residual[:, j]) / np.where(norm > 0, norm, 1)
            score[idx] = -np.inf
            idx.append(int(np.argmax(score)))
            coef = ls(d[:, idx], t[:, j])
            residual[:, j] = t[:, j] - d[:, idx] @ coef
            arrays.extend((np.array(idx, dtype=np.uint8), coef))
        yield Program("sparse", tuple(arrays))


class FitTimeout(TimeoutError):
    pass


def fit_arm(name, z, h, y, seed):
    # The CLI already has a whole-study timer. Never extend that deadline.
    start = perf_counter()
    meta = {"attempts": [], "selected": None}

    def expired(*_):
        raise FitTimeout

    remaining, interval = signal.getitimer(signal.ITIMER_REAL)
    local = remaining == 0 or remaining > SECONDS
    if local:
        previous = signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, SECONDS)
    try:
        programs = _search(name, z, h, y, seed, meta)
    except FitTimeout:
        programs = {}
        meta["timeout"] = True
    finally:
        if local:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            if remaining:
                signal.setitimer(
                    signal.ITIMER_REAL, max(1e-6, remaining - (perf_counter() - start)), interval
                )
    meta["seconds"] = perf_counter() - start
    meta["cap_hit"] = (
        meta.get("timeout", False)
        or meta["seconds"] > SECONDS
        or any(a["bytes"] > BYTES for a in meta["attempts"])
    )
    if meta["cap_hit"]:
        meta["selected"] = None
    return meta, programs


def _search(name, z, h, y, seed, meta):
    programs = {}
    obs = np.repeat(z, 8, axis=0)
    inputs = h.reshape(-1, 2)
    x, xc = inputs[:256], inputs[256:]
    yc = y.reshape(-1, 2)[256:]
    t = (y[:32] - h[:32]).reshape(-1, 2)
    p = poly(obs[:256])
    state = aug(x)
    d = cross(p, state)
    zc = obs[256:]

    def record(label, program, **extra):
        err = program.step(zc, xc) - yc
        row = dict(
            label=label,
            p95=float(np.percentile(np.linalg.norm(err, axis=1), 95)),
            **program.info(),
            **extra,
        )
        meta["attempts"].append(row)
        programs[label] = program
        return row

    if name in ("C", "untruncated"):
        designs = list(aug(h[:32]))
        basis = poly(z[:32])
        checks = [diagnostics(a) for a in [*designs, basis]]
        meta["designs"] = checks
        if all(c["valid"] for c in checks):
            ops = np.array(
                [ls(a, b).ravel() for a, b in zip(designs, y[:32] - h[:32], strict=True)]
            )
            w = ls(basis, ops)
            if name == "C":
                for r in RANKS:
                    if record(r, truncated(w, r))["p95"] <= CHECK:
                        meta["selected"] = r
                        break
            else:
                record("full", Program("affine", (w,)))
    elif name in ("joint_svd", "joint_affine"):
        w = ls(d, t).reshape(10, 6)
        if name == "joint_svd":
            for r in RANKS:
                record(r, truncated(w, r))
        else:
            record("full", Program("affine", (w,)))
    elif name == "linear":
        record("full", Program("linear", (ls(cross(p, x), t).reshape(10, 4),)))
    elif name == "additive":
        record("full", Program("additive", (ls(aug(np.column_stack((x, obs[:256]))), t),)))
    elif name == "omp":
        for k, program in enumerate(omp(d, t), 1):
            record(
                k,
                program,
                indices=[a.tolist() for a in program.arrays[::2]],
                coefficients=[a.tolist() for a in program.arrays[1::2]],
            )
    elif name == "direct":
        chosen = [None, None]
        for degree, width in enumerate(WIDTHS):
            coefs = tuple(ls(d[:, : 3 * width], t[:, j]) for j in range(2))
            program = Program("rule", coefs)
            errors = np.percentile(np.abs(program.step(zc, xc) - yc), 95, axis=0)
            record(degree, program, absolute_p95=errors.tolist())
            for j in range(2):
                if chosen[j] is None and errors[j] <= CHECK:
                    chosen[j] = degree
        meta["degrees"] = chosen
        if None not in chosen:
            record(
                "nested",
                Program("rule", tuple(programs[i].arrays[j] for j, i in enumerate(chosen))),
            )
            meta["selected"] = "nested"
            if chosen == [3, 3]:
                meta["same_outcome_as"] = "joint_affine"
    elif name == "scratch":
        for r in RANKS:
            rng = np.random.default_rng([seed, r])
            init = rng.normal(0, 0.1, 16 * r)
            result = minimize(
                objective,
                init,
                args=(d, t, r),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 200, "ftol": 1e-14, "gtol": 1e-10},
            )
            a = result.x
            record(
                r,
                Program("factor", (a[: 10 * r].reshape(10, r), a[10 * r :].reshape(r, 6))),
                iterations=int(result.nit),
                status=int(result.status),
                message=str(result.message),
                loss=float(result.fun),
            )
    else:
        raise ValueError(name)
    if name not in ("C", "direct") and programs:
        meta["selected"] = min(meta["attempts"], key=lambda a: (a["p95"], a["bytes"]))["label"]
    return programs


ARMS = (
    "C",
    "untruncated",
    "joint_svd",
    "joint_affine",
    "linear",
    "additive",
    "omp",
    "direct",
    "scratch",
)


def submit(z, h, y, seed):
    if z.shape != (48, 2) or h.shape != (48, 8, 2) or y.shape != h.shape:
        raise ValueError("continuous action and complete packet required")
    for a in (z, h, y):
        if a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError("invalid packet")
        a.setflags(write=False)
    fits = {}
    selected = {}
    for name in ARMS:
        info, programs = fit_arm(name, z, h, y, seed)
        fits[name] = info
        selected[name] = programs.get(info["selected"])
        if name == "scratch":
            rank = fits["C"]["selected"]
            selected["scratch_match"] = None if info["cap_hit"] else programs.get(rank)
            info["matched_rank"] = rank
    return fits, selected
