"""Measure signed read coefficients and run the three frozen interventions."""

import numpy as np
import torch

from ..bench import require
from ..s1_metrics import records
from ..s1_model import Questions, blocks, gather, logits, norm, padded, question_inputs, tap
from .inputs import SIDES, SPACES, indices

EPS = 1e-8
TOL = 1e-5


def features(model, cases):
    # Preserve the screen's batch shapes, suffix isolation and position IDs.
    base = model.model
    layers = base.layers[: tap(model)]
    ids, pos, ends = question_inputs(cases, model.device)
    questions = Questions(blocks(base, layers, base.embed_tokens(ids), pos), pos, ends)
    slots = torch.tensor([c.row.writes for c in cases], device=model.device)
    slots = torch.stack((slots, slots - 1), dim=1)
    writes = {}
    for side in SIDES:
        ids = padded(
            [c.row.original if side == "original" else c.wrong() for c in cases], model.device
        )
        h = blocks(
            base,
            layers,
            base.embed_tokens(ids),
            torch.arange(ids.size(1), device=model.device)[None],
            suffix=False,
        )
        writes[side] = norm(model)(
            h[torch.arange(len(cases), device=model.device)[:, None, None], slots]
        )
    return questions, writes


@torch.no_grad()
def mixture(head, key, value, beta, x):
    # For fixed contextual K and beta, even the delta recurrence is linear in V.
    eye = torch.eye(key.size(1), device=key.device, dtype=key.dtype).expand(len(key), -1, -1)
    state = head.scan((key, value, beta))
    mix = head.scan((key, eye, beta))
    read = head.read(x, state)
    a = head.direction(x) @ mix
    checks = {}
    for name, actual, rebuilt in (("state", state, mix @ value), ("read", read, a @ value)):
        size = actual.flatten(1).norm(dim=1)
        error = (actual - rebuilt).flatten(1).norm(dim=1) / size.clamp_min(EPS)
        maximum = error.max().item()
        require(maximum <= TOL, f"{name} reconstruction failed, max error {maximum}")
        checks[name + "_error"] = error.cpu().numpy()
        checks[name + "_small"] = (size < EPS).cpu().numpy()
    return state, read, a, checks


def oracle_delta(head, value, target, stock):
    # Privileged slot access at every suffix position. Only this branch sees target.
    rows = value[torch.arange(len(value), device=value.device)[:, None], target]
    raw = (head.alpha * head.scale * head.output(rows)).unsqueeze(2)
    size = raw.norm(dim=-1, keepdim=True)
    desired = stock.norm(dim=-1, keepdim=True).reshape(len(value), 8, -1, 1)
    scaled = raw * (desired / size.clamp_min(EPS))
    error = (scaled.norm(dim=-1, keepdim=True) - desired).abs()
    require(((error <= EPS + TOL * desired) | (size < EPS)).all().item(), "oracle norm mismatch")
    return scaled.reshape_as(stock), (size < EPS).reshape(len(value), 8)


def geometry(a, read, questions, meta, lengths):
    b = len(a)
    end = questions.ends.cpu().numpy().reshape(b, 8)
    a = a.cpu().numpy().reshape(b, 8, -1, 16)
    i, j = np.indices(end.shape)
    delim = a[i, j, end]
    r = gather(read.reshape(b * 8, -1, read.size(-1)), questions.ends).reshape(b, 8, -1)
    variation = (r - r.mean(dim=1, keepdim=True)).norm(dim=-1)
    valid = np.arange(a.shape[2]) <= end[:, :, None]
    result = {
        "a": delim,
        "read_deviation": variation.cpu().numpy(),
        "read_norm": r.norm(dim=-1).cpu().numpy(),
    }
    # Right-align variable length stems at the last valid token. All other
    # suffix summaries exclude padding, including padding within a batch.
    offset = np.arange(int(lengths.max()))
    for field in ("target", "name", "relation"):
        v = a[i, j, :, meta[field]]
        result["suffix_" + field] = (v * valid).sum(-1)
        result["stem_" + field] = np.where(
            offset < lengths[:, :, None], np.take_along_axis(v, end[:, :, None] - offset, axis=2), 0
        )
    return result


def score(x, cases, values, reference=None):
    # In both prefixes save losses on both y and z. records("wrong")
    # always computes those two targets, regardless of the input prefix.
    rows = records(x, cases, values, "wrong")
    result = {}
    for space in SPACES:
        for name, field in (("top", "top"), ("y", "original_nll"), ("z", "nll")):
            result[space + "_" + name] = np.asarray([r[space][field] for r in rows])
    if reference is not None:
        side, expected = reference
        require([r["index"] for r in expected] == [c.index for c in cases], "stock index mismatch")
        errors = []
        for space in SPACES:
            require(
                np.array_equal(result[space + "_top"], [r[space]["top"] for r in expected]),
                "stock prediction mismatch",
            )
            fields = [("y", "nll")] if side == "original" else [("z", "nll"), ("y", "original_nll")]
            for name, field in fields:
                old = np.asarray([r[space][field] for r in expected])
                errors.append(np.abs(result[space + "_" + name] - old))
        error = np.maximum.reduce(errors)
        require(error.max() <= TOL, f"stock loss mismatch on {side}, max error {error.max()}")
        result["replay_error"] = error
    return result


def injection_ratio(delta, q):
    size = delta.reshape_as(q.hidden).norm(dim=-1)
    h = q.hidden.float().norm(dim=-1)
    valid = torch.arange(size.size(1), device=size.device) <= q.ends[:, None]

    def power(x):
        return (x.square() * valid).sum(1)

    return (power(size) / power(h).clamp_min(EPS)).sqrt().reshape(-1, 8).cpu().numpy()


@torch.no_grad()
def measure(model, cases, lengths, heads, predictions, values, start):
    q, writes = features(model, cases)
    h = q.hidden.reshape(len(cases), -1, q.hidden.size(-1))
    x = norm(model)(h)
    data = indices(cases)
    target = torch.as_tensor(data["target"], device=model.device)
    data["lengths"] = lengths
    data["tokens"] = q.ends.cpu().numpy().reshape(-1, 8) + 1
    for arm, head in heads.items():
        for side in SIDES:
            prefix = f"{arm}/{side}/"
            k, v, beta = head.extract(writes[side][:, 0])
            before = head.extract(writes[side][:, 1])[0]
            for route, key in (("stock", k), ("pre", before)):
                state, read, a, checks = mixture(head, key, v, beta, x)
                delta = head.alpha * head.scale * head.output(read)
                ref = None
                if route == "stock":
                    stock = delta
                    ref = (side, predictions[arm][side][start : start + len(cases)])
                fields = score(logits(model, q, head, state), cases, values, ref)
                fields.update(checks)
                fields.update(geometry(a, read, q, data, lengths))
                fields["rms"] = injection_ratio(delta, q)
                data.update({prefix + route + "/" + k: val for k, val in fields.items()})
            forced, small = oracle_delta(head, v, target, stock)
            oq = Questions(q.hidden + forced.reshape_as(q.hidden).to(h.dtype), q.positions, q.ends)
            fields = score(logits(model, oq), cases, values)
            fields.update(rms=injection_ratio(forced, q), small=small.cpu().numpy())
            data.update({prefix + "oracle/" + k: val for k, val in fields.items()})
    require(all(np.isfinite(v).all() for v in data.values()), "nonfinite measurements")
    return data
