"""Blind X5 operator replacement. No teacher, checkpoint, split seed or truth access."""

import base64
import hashlib
import itertools
import signal
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from scipy.linalg import expm, schur
from scipy.optimize import minimize
from scipy.special import ndtr

LAMBDAS = (1e-10, 1e-6, 1e-2)
DEGREES = {"linear": 1, "cubic": 3, "sixth": 6, "matrix": 4}
BASES = (*DEGREES, "frozen")
CLASSICAL = (*BASES, "regression")
ARMS = (*CLASSICAL, "adapt")
LIMIT = 0.005
SECONDS = 30
BYTES = 3072
UPPER = np.triu_indices(4, 1)


def project(x):
    u, _, v = np.linalg.svd(x)
    u[:, :, -1] *= np.linalg.det(u @ v)[:, None].round()
    return u @ v


def recover(h, y):
    sv = np.linalg.svd(h, compute_uv=False)
    if np.any(sv[:, -1] <= 1e-10 * sv[:, 0]):
        return None, None, {"refusal": "rank"}
    cond = float(np.max(sv[:, 0] / sv[:, -1]))
    q = project(y @ h.transpose(0, 2, 1))
    norm = np.linalg.norm(y, axis=(1, 2))
    if (norm == 0).any():
        return None, None, {"refusal": "zero target"}
    residual = np.linalg.norm(q @ h - y, axis=(1, 2)) / norm
    diag = {
        "max_condition": cond,
        "max_relative": float(residual.max()),
        "p95_relative": float(np.percentile(residual, 95)),
    }
    if cond > 1e4 or residual.max() > 1e-5:
        return None, None, {**diag, "refusal": "probe"}
    # A real rotation is normal, hence its complex Schur form is diagonal.
    t, v = map(np.stack, zip(*(schur(m, output="complex") for m in q), strict=True))
    eig = np.diagonal(t, axis1=1, axis2=2)
    diag["cut_distance"] = float(np.min(np.abs(1 + eig)))
    if diag["cut_distance"] <= 1e-4:
        return q, None, {**diag, "refusal": "cut"}
    log = (v * np.log(eig)[:, None, :]) @ v.conj().transpose(0, 2, 1)
    sym = (log.real + log.real.transpose(0, 2, 1)) / 2
    skew = log.real - sym
    for name, value in (("imaginary", log.imag), ("symmetric", sym), ("roundtrip", expm(skew) - q)):
        diag[name] = float(np.linalg.norm(value, axis=(1, 2)).max())
        if not diag[name] <= 1e-7:
            return q, None, {**diag, "refusal": name}
    return q, skew[:, UPPER[0], UPPER[1]], diag


def augment(x):
    return np.column_stack((x, np.ones(len(x))))


def basis(x, degree):
    # Graded lexicographic products, followed by intercept. Common to fit/deploy.
    cols = {(i,): x[:, i] for i in range(3)}
    for d in range(2, degree + 1):
        for idx in itertools.combinations_with_replacement(range(3), d):
            cols[idx] = cols[idx[:-1]] * x[:, idx[-1]]
    if isinstance(x, torch.Tensor):
        return torch.stack([*cols.values(), torch.ones_like(x[:, 0])], dim=1)
    return augment(np.column_stack(list(cols.values())))


def ridge(x, y, lam):
    # Last feature is one. Augmented least squares avoids normal equations.
    penalty = np.sqrt(lam) * np.eye(x.shape[1])[:-1]
    return np.linalg.lstsq(
        np.vstack((x, penalty)), np.vstack((y, np.zeros((len(penalty), y.shape[1])))), rcond=None
    )[0]


def solve(theta, x, y, lam):
    u = x @ theta.reshape(4, 64)
    cdf = ndtr(u)
    features = augment(u * cdf)
    w = ridge(features, y, lam)
    e = features @ w - y
    loss = np.sum(e**2) + lam * np.sum(w[:-1] ** 2)
    # Envelope derivative. The ridge minimizer is stationary in w.
    derivative = cdf + u * np.exp(-0.5 * u * u) / np.sqrt(2 * np.pi)
    grad = 2 * x.T @ ((e @ w[:-1].T) * derivative)
    return loss, grad.ravel(), w


@dataclass(frozen=True)
class Program:
    kind: str
    weights: tuple

    def binary(self):
        blob = bytes([1, BASES.index(self.kind), len(self.weights)])
        for a in self.weights:
            blob += bytes(a.shape) + a.astype("<f4").tobytes()
        return blob

    def info(self):
        b = self.binary()
        m, n = self.weights[-1].shape
        flops = 3 + n * (2 * m - 1)
        if self.kind == "frozen":
            flops += 64 * 7
        else:
            flops += m - 4
        return {
            "bytes": len(b),
            "sha256": hashlib.sha256(b).hexdigest(),
            "binary_b64": base64.b64encode(b).decode(),
            "scalars": sum(a.size for a in self.weights),
            "flops_per_step": flops + 28 + (0 if self.kind == "matrix" else 16),
            "gelu": 64 if self.kind == "frozen" else 0,
            "special": "proper_svd4" if self.kind == "matrix" else "matrix_exp4",
        }

    def deploy(self):
        weights = tuple(torch.tensor(a, dtype=torch.float32) for a in self.weights)

        def operator(z):
            x = z / np.pi
            if self.kind == "frozen":
                h = torch.nn.functional.gelu(
                    torch.column_stack((x, torch.ones_like(x[:, 0]))) @ weights[0]
                )
                f = torch.column_stack((h, torch.ones_like(x[:, 0])))
            else:
                f = basis(x, DEGREES[self.kind])
            e = f @ weights[-1]
            if self.kind == "matrix":
                u, _, v = torch.linalg.svd(e.reshape(-1, 4, 4))
                u[:, :, -1] *= torch.sign(torch.linalg.det(u @ v))[:, None]
                return u @ v
            a = torch.zeros((len(z), 4, 4), dtype=z.dtype)
            a[:, UPPER[0], UPPER[1]] = e
            return torch.linalg.matrix_exp(a - a.transpose(1, 2))

        return operator


def program(kind, *weights):
    arrays = tuple(np.array(a, dtype=np.float32) for a in weights)
    for a in arrays:
        if not np.isfinite(a).all():
            raise ValueError("nonfinite deployed weight")
        a.setflags(write=False)
    return Program(kind, arrays)


def rank_key(row):
    return row["check_p95"], row["bytes"], -row["lambda"]


@contextmanager
def fit_budget(used):
    """Interrupt a search at the procedure cap, preserving the outer study timer."""
    left = SECONDS - used
    if left <= 0:
        raise TimeoutError("procedure cap")
    remaining, interval = signal.getitimer(signal.ITIMER_REAL)
    if 0 < remaining <= left:
        yield
        return

    def stop(*_):
        raise TimeoutError("procedure cap")

    start = perf_counter()
    previous = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, left)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if remaining:
            signal.setitimer(
                signal.ITIMER_REAL, max(1e-6, remaining - (perf_counter() - start)), interval
            )


def submit(z, h, y, initial, *, shared_s=0.0):
    """The final 64 actions are strictly for selection. Return every trial."""
    if (
        z.shape != (320, 3)
        or h.shape != (320, 4, 4)
        or y.shape != h.shape
        or initial.shape != (4, 64)
    ):
        raise ValueError("incomplete observations")
    if not all(np.isfinite(a).all() for a in (z, h, y, initial)):
        raise ValueError("nonfinite packet")
    start = perf_counter()
    with fit_budget(shared_s):
        q, target, diagnostics = recover(h, y)
    prep = shared_s + perf_counter() - start
    report = {"diagnostics": diagnostics, "preprocess_s": prep, "fits": {}}
    fits = report["fits"]
    selected = {}
    x = z[:256].astype(float) / np.pi
    x1 = augment(x)
    check_z = torch.tensor(z[256:], dtype=torch.float32)

    def assess(model, lam):
        with torch.no_grad():
            pred = model.deploy()(check_z).double().numpy() @ h[256:]
        error = np.linalg.norm(pred - y[256:], axis=1)
        if not np.isfinite(error).all():
            raise ValueError("nonfinite check")
        return {"lambda": lam, "check_p95": float(np.percentile(error, 95)), **model.info()}

    def finish(name, trials, seconds, **extra):
        model, row = min(trials, key=lambda t: rank_key(t[1]))
        cap = seconds > SECONDS or any(t[1]["bytes"] > BYTES for t in trials)
        ok = not cap and row["check_p95"] <= LIMIT and not extra.get("invalid", False)
        fits[name] = {
            "attempts": [r for _, r in trials],
            "winner": row["sha256"],
            "lambda": row["lambda"],
            "check_p95": row["check_p95"],
            "seconds": seconds,
            "cap_hit": cap,
            "submitted": ok,
            **extra,
        }
        if ok:
            selected[name] = model
        return model, row

    fixed = []
    for name in BASES:
        if q is None or (target is None and name != "matrix"):
            continue
        then = perf_counter()
        used = (
            prep if name == "frozen" else prep + sum(fits[k]["seconds"] - prep for k, _, _ in fixed)
        )
        with fit_budget(used):
            trials = []
            if name != "frozen":
                d = basis(x, DEGREES[name])
                t = q[:256].reshape(-1, 16) if name == "matrix" else target[:256]
            for lam in LAMBDAS:
                if name == "frozen":
                    w = solve(initial, x1, target[:256], lam)[2]
                    model = program("frozen", initial, w)
                else:
                    model = program(name, ridge(d, t, lam))
                trials.append((model, assess(model, lam)))
            best = finish(name, trials, prep + perf_counter() - then)
        if name != "frozen":
            fixed.append((name, *best))

    if target is not None:
        source, model, row = min(fixed, key=lambda b: rank_key(b[2]))
        seconds = prep + sum(fits[k]["seconds"] - prep for k in DEGREES)
        finish("regression", [(model, row)], seconds, source=source)
        then = perf_counter()
        with fit_budget(fits["frozen"]["seconds"]):
            lam = fits["frozen"]["lambda"]
            opt = minimize(
                lambda a: solve(a, x1, target[:256], lam)[:2],
                initial.ravel().copy(),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 200, "ftol": 1e-15, "gtol": 1e-12},
            )
            loss, grad, w = solve(opt.x, x1, target[:256], lam)
            model = program("frozen", opt.x.reshape(4, 64), w)
            trial = assess(model, lam)
            finish(
                "adapt",
                [(model, trial)],
                fits["frozen"]["seconds"] + perf_counter() - then,
                initialized_from=fits["frozen"]["winner"],
                iterations=int(opt.nit),
                status=int(opt.status),
                message=str(opt.message),
                evaluations=int(opt.nfev),
                loss=float(loss),
                gradient_norm=float(np.linalg.norm(grad)),
                invalid=not (opt.success or (opt.status == 1 and opt.nit == 200)),
            )
    for name in ARMS:
        if name not in fits:
            fits[name] = {
                "submitted": False,
                "refusal": diagnostics["refusal"],
                "cap_hit": prep > SECONDS,
                "seconds": prep,
                "attempts": [],
            }
    return report, selected
