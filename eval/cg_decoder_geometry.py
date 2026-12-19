"""Frozen cross-key probes. All offline comparisons use row batches in FP64."""

from statistics import fmean
from typing import NamedTuple

import numpy as np
import torch

from slrn.matrix_state import rmsnorm_fixed

from .cg_path_geometry import _decay

LAGS = (192, 16, 128, 255)


def key_pairs():
    ids = np.random.default_rng(61).permutation(4095)
    return ids[ids > 1][:64].reshape(32, 2).tolist()


def bases():
    rng = np.random.default_rng(62)
    return [torch.from_numpy(np.linalg.qr(rng.standard_normal((256, 64)))[0]) for _ in range(4)]


def _check(actual, expected, label):
    if not torch.isfinite(expected).all() or not torch.allclose(
        actual, expected, atol=1e-6, rtol=1e-5
    ):
        raise ValueError(f"failed {label}")
    return float((actual - expected).abs().max())


class Factors(NamedTuple):
    a: torch.Tensor
    b: torch.Tensor
    row_basis_t: torch.Tensor
    polar: torch.Tensor
    left_inverse: torch.Tensor


def factors(memory):
    """Stop before any fixed-rank inverse or polar factor if numerical rank is lost."""
    a, b = [m.weight.detach().double() for m in (memory.W_read_a, memory.W_read_b)]
    if a.shape != (32, 256) or b.shape != (256, 32):
        raise ValueError("unexpected decoder size")
    _, sa, vt = torch.linalg.svd(a, full_matrices=False)
    ub, sb, vbt = torch.linalg.svd(b, full_matrices=False)
    u, s, w = torch.linalg.svd(b @ a)
    spectra = {"A": sa, "B": sb, "BA": s}
    ranks = {k: int((v > 1e-6 * v[0]).sum()) for k, v in spectra.items()}
    if set(ranks.values()) != {32}:
        raise ValueError(f"decoder rank failure {ranks}")
    p = u[:, :32] @ w[:32]
    inv = (vbt.T / sb) @ ub.T
    stats = {
        "ranks": ranks,
        "singular_values": {k: v.tolist() for k, v in spectra.items()},
        "gram_max_error": _check(p.T @ p, vt.T @ vt, "polar Gram matrix"),
        "inverse_max_error": _check(inv @ b, torch.eye(32, dtype=b.dtype), "B left inverse"),
    }
    return Factors(a, b, vt, p, inv), stats


def compare(pair):
    """A tie with any rival loses. Count repeated best predictions in each direction."""
    norms = pair.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("undefined dictionary direction")
    left, right = pair / norms
    scores = left @ right.T
    diag = scores.diag()
    predictions = [scores.argmax(dim) for dim in (1, 0)]
    scores.fill_diagonal_(-torch.inf)
    out = []
    for dim, pred in zip((1, 0), predictions, strict=True):
        other, rival = scores.max(dim)
        gap = diag - other
        worst = int(gap.argmin())
        out.append(
            {
                "hits": int((gap > 0).sum()),
                "ties": int((gap == 0).sum()),
                "collisions": len(pred) - len(pred.unique()),
                "mean_gap": float(gap.mean()),
                "min_gap": float(gap[worst]),
                "worst_byte": worst,
                "rival": int(rival[worst]),
            }
        )
    return out


def _pair(x, matrices, refs):
    a, b, vt, p, inv = matrices
    h = x @ a.T
    y = h @ b.T
    data = {"x": x, "V": x @ vt.T, "A": h, "BA": y, "P": x @ p.T}
    details = {k: compare(v) for k, v in data.items()}
    for i, ref in enumerate(refs):
        projected = x @ ref
        for width in (32, 64):
            details[f"random{width}_{i}"] = compare(projected[..., :width])
    accuracy = {k: sum(d["hits"] for d in v) / 512 for k, v in details.items()}
    for width in (32, 64):
        key = f"random{width}"
        accuracy[key] = fmean(accuracy.pop(f"{key}_{i}") for i in range(len(refs)))
    return {
        "accuracy": accuracy,
        "directions": details,
        "recovery_max_error": _check(y @ inv.T, h, "hidden recovery"),
    }


@torch.inference_mode()
def probe(model, block, matrices, refs):
    """Reuse the actual bound writes at all lags. The gate depends only on the key."""
    memory = model.blocks[block].memory
    value = model.value(torch.arange(256)).repeat(2, 1)
    mask = torch.ones(512, dtype=torch.bool)
    decay = {lag: _decay(memory, lag) for lag in LAGS}
    results = {str(lag): [] for lag in LAGS}
    for keys in key_pairs():
        q = model.key(torch.tensor(keys).repeat_interleave(256))
        write = memory.write(q, value, mask)
        normalized = rmsnorm_fixed(q)
        unit = memory._key_factor(normalized).unflatten(-1, memory.state_shape)
        gate = memory.W_gate(torch.cat((normalized, q.new_zeros(512, 3)), dim=-1)).softmax(-1)
        for lag in LAGS:
            state = write * decay[lag]
            matched = memory.match(state, unit).reshape(512, 16, 16)
            x = (matched * gate[..., None]).reshape(2, 256, 256)
            left, right = matched.chunk(2)
            result = _pair(x.double(), matrices, refs)
            result.update(keys=keys, uniform_max_error=_check(left, right, "uniform gate") / 16)
            results[str(lag)].append(result)
    return results
