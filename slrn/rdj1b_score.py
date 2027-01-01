"""RD-J1B independent assessment, frame checks and timing."""

import base64
import hashlib
from time import perf_counter

import numpy as np

from . import rdj1a_fit as classic
from . import rdj1a_score as score
from . import rdj1a_world as world
from . import rdj1b_program as program
from . import x5g1_fit
from .frozen_study import check


def interface():
    # I-035h is a two-dimensional, external affine interpreter. Probe both
    # layouts with the required deployment dtype before any candidate fit.
    probes = {}
    for kind, shapes in (("factor", [(10, 1), (1, 6)]), ("affine", [(10, 6)])):
        try:
            x5g1_fit.Program(kind, tuple(np.zeros(s, np.float32) for s in shapes))
        except ValueError as exc:
            probes[kind] = str(exc)
        else:
            raise ValueError("I-035h now accepts FP32, review interface")
    return {
        "fp32_rejections": probes,
        "unsupported_widths": [4, 8],
        "native_runtime": False,
        "eligible": False,
    }


def checked(row):
    blob = base64.b64decode(row["program"], validate=True)
    check(
        hashlib.sha256(blob).hexdigest() == row["sha256"] and len(blob) == row["bytes"],
        "program changed",
    )
    return blob


@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def validation(cell, unit, api):
    enc, dec, step = api
    x, a, y = cell.dev
    h = enc(cell.renderer.render(x))
    alive = np.ones(len(x), bool)
    loss = 0.0
    for j, op in enumerate(a.transpose(1, 0, 2)):
        h = step(h, op)
        err, _ = score.distances(cell.renderer, dec(h).astype(float), y[:, j], unit)
        alive &= np.isfinite(h).all(1) & np.isfinite(err)
        if j in (0, 3):
            loss += 0.5 * score.rate(np.where(alive, err, np.inf)) / world.DEPTHS[j + 1]
    return loss


def panel(cell, relabel):
    x, a, y = cell.panels["fresh/64"]
    if relabel:
        a = a @ world.LABEL
    return (
        cell.renderer.render(x).astype(np.float32),
        a.astype(np.float32),
        cell.renderer.render(y[:, -1]),
    )


@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def frames(api, x, a, y, unit):
    enc, dec, step = api

    def forward(h):
        return np.roll(-h, 1, axis=1)

    def back(h):
        return -np.roll(h, -1, axis=1)

    z = enc(x)
    wrong = forward(z)
    conjugated = wrong.copy()
    for op in a.transpose(1, 0, 2):
        z = step(z, op)
        wrong = step(wrong, op)
        conjugated = forward(step(back(conjugated), op))
    plain = dec(z)
    positive = dec(back(conjugated))
    valid = np.isfinite(plain).all(1)
    check(np.array_equal(valid, np.isfinite(positive).all(1)), "frame validity drift")
    diff = float(abs(plain[valid] - positive[valid]).max(initial=0))
    check(diff <= 1e-5, "conjugation drift")
    error = np.linalg.norm(dec(wrong) - y, axis=1) / unit
    return {
        "positive_max": diff,
        "finite_pairs": int(valid.sum()),
        "wrong": score.summary(error, 0.05),
    }


def assess(cell, unit, row, relabel):
    api = program.restore(checked(row))
    # A tuple selects the evaluator's FP64 truth path. All three adapter
    # functions convert observations/actions back to FP32 before inference.
    result = score.evaluate(cell, api, unit, relabel)
    result["frame_control"] = frames(api, *panel(cell, relabel), unit)
    return result


def batched_inputs(cell, relabel):
    x, a, _ = panel(cell, relabel)
    return x, a.transpose(1, 0, 2)


@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def timing(apis, cell, relabel):
    x, actions = batched_inputs(cell, relabel)
    result = {name: {} for name in apis}
    names = list(apis)
    for n in (1, 128):
        samples = {name: [] for name in names}
        finite = {}
        for j in range(5):
            for name in names if j % 2 == 0 else names[::-1]:
                enc, dec, step = apis[name]
                start = perf_counter()
                h = enc(x[:n])
                for a in actions:
                    h = step(h, a[:n])
                pred = dec(h)
                samples[name].append(perf_counter() - start)
                finite[name] = bool(np.isfinite(pred).all())
        for name, v in samples.items():
            result[name][str(n)] = {
                "samples_s": v,
                "median_s": float(np.median(v)),
                "finite": finite[name],
                "operations": {"encode": n, "transition": 64 * n, "decode": n},
            }
    return result


def cost(times, fit_s):
    return {
        "acquisition_s": fit_s,
        "d64": times,
        "total_s": {str(n): fit_s + n * times["1"]["median_s"] for n in (1, 4, 16, 64, 256)},
    }


def classic_api(blob):
    m = classic.load(blob)
    return score.functions(m)
