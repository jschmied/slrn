"""Per-position sign controls for the frozen target-row intervention."""

import json

import numpy as np
import torch

from ..bench import require
from ..s1_model import Questions, logits, norm
from ..stage0 import sha
from .inputs import SCREEN, SIDES, SPACES, indices
from .metrics import functional
from .readout import EPS, TOL, features, injection_ratio, mixture, oracle_delta, score

PRIOR = "ff35d77685f52ec4fff845ed02c3beea120c345439ed7633eb301401997defd8"
ARMS = ("GADD", "GDELTA", "COMMON")
ROUTES = ("stock", "positive", "signed", "opposite")


def admit(root):
    path = root / "report.json"
    require(
        not (root / "interrupted.json").exists() and sha(path) == PRIOR,
        "missing or stale addressing receipt",
    )
    report = json.loads(path.read_text())
    require(
        report["screen_sha256"] == SCREEN
        and report["decision"] == "stop_for_review"
        and report["frozen"]
        and report["controls"]
        and report["batches"] == 32
        and sha(root / "plan.json") == report["plan_sha256"]
        and sha(root / "completed.json") == report["completed_sha256"],
        "addressing provenance",
    )
    return report["files"]


def load_batch(root, hashes, i):
    path = root / f"batch-{i:02}.npz"
    require(sha(path) == hashes[path.name], f"addressing batch {i} digest")
    with np.load(path, allow_pickle=False) as receipt:
        return dict(receipt)


def force(a, target, positive):
    """Select the actual slot coefficient for each isolated suffix position."""
    b, questions = target.shape
    weights = a.reshape(b, questions, -1, a.size(-1))
    coef = weights.gather(-1, target[:, :, None, None].expand(-1, -1, weights.size(2), 1))
    # Keep every position at stock norm. Report exact zero ties separately.
    sign = torch.where(coef < 0, -1.0, 1.0).reshape(b, -1, 1)
    signed = sign * positive
    return coef.squeeze(-1), {"positive": positive, "signed": signed, "opposite": -signed}


def replay(fields, prior, prefix):
    errors = []
    for space in SPACES:
        top = space + "_top"
        require(np.array_equal(fields[top], prior[prefix + top]), f"top drift {prefix}{space}")
        for label in ("y", "z"):
            k = space + "_" + label
            errors.append(np.abs(fields[k] - prior[prefix + k]))
    err = np.maximum.reduce(errors)
    require(err.max() <= TOL, f"loss drift {prefix} max {err.max()}")
    return err


def check_coefficients(coef, meta, prior, prefix):
    """Cross-check valid token sums, aligned stems and the delimiter against c0c40db."""
    target = meta["target"]
    delimiter = np.take_along_axis(prior[prefix + "a"], target[..., None], axis=-1)[..., 0]
    end = meta["tokens"] - 1
    offset = np.arange(int(meta["lengths"].max()))
    stem = np.take_along_axis(coef, end[..., None] - offset, axis=-1)
    stem = np.where(offset < meta["lengths"][..., None], stem, 0)
    error = np.maximum.reduce(
        [
            abs(delimiter - stem[:, :, 0]),
            abs(prior[prefix + "stem_target"] - stem).max(-1),
            abs(prior[prefix + "suffix_target"] - coef.sum(-1)),
        ]
    )
    require(error.max() <= TOL, f"coefficient drift {prefix} max {error.max()}")
    return error


@torch.no_grad()
def measure(model, cases, lengths, heads, predictions, values, start, prior):
    q, writes = features(model, cases)
    h = q.hidden.reshape(len(cases), -1, q.hidden.size(-1))
    x = norm(model)(h)
    data = indices(cases)
    data.update(lengths=lengths, tokens=q.ends.cpu().numpy().reshape(-1, 8) + 1)
    require(all(np.array_equal(v, prior[k]) for k, v in data.items()), "addressing index drift")
    target = torch.as_tensor(data["target"], device=model.device)
    for arm, head in heads.items():
        for side in SIDES:
            prefix = f"{arm}/{side}/"
            k, v, beta = head.extract(writes[side][:, 0])
            state, read, a, checks = mixture(head, k, v, beta, x)
            stock = head.alpha * head.scale * head.output(read)
            ref = (side, predictions[arm][side][start : start + len(cases)])
            baseline = score(logits(model, q, head, state), cases, values, ref)
            baseline["prior_error"] = replay(baseline, prior, prefix + "stock/")
            baseline["rms"] = injection_ratio(stock, q)
            data.update({prefix + "stock/" + key: val for key, val in baseline.items()})

            positive, small = oracle_delta(head, v, target, stock)
            require(not small.any().item(), "degenerate projected target row")
            coef, forced = force(a, target, positive)
            coef = coef.cpu().numpy()
            valid = np.arange(coef.shape[2]) < data["tokens"][..., None]
            coef = np.where(valid, coef, 0)
            checks["coefficient_error"] = check_coefficients(coef, data, prior, prefix + "stock/")
            checks["coefficient"] = coef
            checks["small_stock"] = (
                stock.norm(dim=-1).reshape(coef.shape).cpu().numpy() < EPS
            ) & valid
            data.update({prefix + key: val for key, val in checks.items()})
            for route, delta in forced.items():
                question = Questions(
                    q.hidden + delta.reshape_as(q.hidden).to(h.dtype), q.positions, q.ends
                )
                fields = score(logits(model, question), cases, values)
                if route == "positive":
                    fields["prior_error"] = replay(fields, prior, prefix + "oracle/")
                fields["rms"] = injection_ratio(delta, q)
                require(
                    np.allclose(fields["rms"], baseline["rms"], rtol=TOL, atol=EPS),
                    "stock norm mismatch",
                )
                data.update({prefix + route + "/" + key: val for key, val in fields.items()})
    require(all(np.isfinite(v).all() for v in data.values()), "nonfinite polarity batch")
    return data


def counts(coef, tokens, lengths):
    positions = np.arange(coef.shape[-1])
    end = tokens[..., None] - 1
    valid = positions <= end

    def describe(mask):
        x = coef[mask]
        return {
            "count": int(x.size),
            "negative": int((x < 0).sum()),
            "positive": int((x > 0).sum()),
            "zero": int((x == 0).sum()),
            "near_zero": int((np.abs(x) <= EPS).sum()),
        }

    return {
        "suffix": describe(valid),
        "stem": describe(valid & (positions > end - lengths[..., None])),
        "delimiter": describe(positions == end),
        "mixed_sign_queries": int(
            (((coef < 0) & valid).any(-1) & ((coef > 0) & valid).any(-1)).sum()
        ),
    }


def summarize(data, arm, values):
    report = {}
    for side in SIDES:
        prefix = f"{arm}/{side}/"
        diag = counts(data[prefix + "coefficient"], data["tokens"], data["lengths"])
        for key in (
            "read_error",
            "state_error",
            "coefficient_error",
            "stock/replay_error",
            "stock/prior_error",
            "positive/prior_error",
        ):
            diag[key + "_max"] = float(data[prefix + key].max())
        for key in ("small_stock", "state_small", "read_small"):
            diag[key] = int(data[prefix + key].sum())
        diag["max_rms_error"] = max(
            float(abs(data[prefix + r + "/rms"] - data[prefix + "stock/rms"]).max())
            for r in ROUTES[1:]
        )
        report[side] = diag
    contrasts = (("signed", "positive"), ("signed", "opposite"))
    for space in SPACES:
        report[space] = functional(data, arm, space, values, ROUTES, contrasts)
    return report
