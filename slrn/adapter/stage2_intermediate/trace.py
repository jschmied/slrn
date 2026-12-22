"""One batch at a time. Compare intermediate residuals to the same untouched suffix."""

import numpy as np
import torch

from ..bench import require
from ..s1_model import blocks, gather
from ..stage2.bridge import read
from ..stage2_h2.bridge import norm
from ..stage2_h2.protocol import SIDES
from ..stage2_trace.capture import project
from .metrics import FITS, READERS

TRACED = ("original", "edited", "shuffled", "zero")
MARGINS = ("vs_space", "vs_rival")


def trajectory(base, q, h):
    result = {26: gather(h, q.ends)}
    for i, layer in enumerate(base.layers[-2:], 27):
        h = blocks(base, [layer], h, q.positions)
        result[i] = gather(h, q.ends)
    return result


def relative(x, y):
    return (x.float() - y.float()).norm(dim=-1) / norm(y)


def same(left, right):
    return left.keys() == right.keys() and all(torch.equal(x, right[k]) for k, x in left.items())


@torch.no_grad()
def measure(model, bank, readers, values, gold, new):
    require(tuple(readers) == READERS and len(bank.questions["L"]) == 1, "one batch required")
    require(not bank.signals["zero"].any(), "zero signal drift")
    base = model.model
    q = bank.questions["L"][0]
    clean = trajectory(base, q, q.hidden)
    final = gather(bank.questions["H"][0].hidden, q.ends)
    require(torch.equal(final, base.norm(clean[28])), "prefix mismatch")
    scores, traces = {}, {}

    def emit(target, prefix, fields):
        for k, x in fields.items():
            target[prefix + "/" + k] = x.reshape(-1, 8).cpu().numpy()

    def probes(x, y):
        return project(model.lm_head(x), y.flatten(), values)

    baselines = {}
    for variant, y in (("original", gold), ("edited", new)):
        for i, x in clean.items():
            for kind, state in (("raw", x), ("lens", base.norm(x))):
                row = probes(state, y)
                baselines[variant, i, kind] = row
                emit(traces, f"bypass/{variant}/{i}/{kind}", row)

    bypass = baselines["original", 28, "lens"]
    for a, b in readers.items():
        site = "L" if a in FITS else "H"
        question = bank.questions[site][0]
        for side in SIDES:
            prefix = f"{a}/{side}"
            signal = bank.signals[side]
            variant = "edited" if side == "edited" else "original"
            y = new if side == "edited" else gold
            logits, _ = read(model, question, site, b, signal)
            output = project(logits, y.flatten(), values)
            del logits
            injected = b(question.hidden, None, (signal, question.ends))
            changed = gather(injected, question.ends)
            realized = relative(changed, gather(question.hidden, question.ends))
            if side == "zero":
                require(not realized.any() and same(output, bypass), "zero versus bypass drift")
            emit(scores, prefix, dict(output, realized=realized))
            if site != "L" or side not in TRACED:
                continue
            for i, x in trajectory(base, q, injected).items():
                key = f"{prefix}/{i}"
                emit(traces, key, {"relative": relative(x, clean[i])})
                for kind, state in (("raw", x), ("lens", base.norm(x))):
                    row = probes(state, y)
                    ref = baselines[variant, i, kind]
                    if side == "zero":
                        require(torch.equal(x, clean[i]) and same(row, ref), "zero trace drift")
                    if i == 28 and kind == "lens":
                        require(same(row, output), "lens versus output drift")
                    delta = {"delta_" + k: row[k] - ref[k] for k in MARGINS}
                    emit(traces, key + "/" + kind, {**row, **delta})
    return scores, traces


def summarize(trace, scores):
    """Check all paired gains, including the edited gold baseline."""
    shape = scores["gold"].shape
    require(all(v.shape == shape and np.isfinite(v).all() for v in trace.values()), "trace drift")
    result = {}
    for arm in FITS:
        for side in TRACED:
            key = f"{arm}/{side}"
            baseline = "edited" if side == "edited" else "original"
            for i in (26, 27, 28):
                change = trace[f"{key}/{i}/relative"]
                if i == 26:
                    require(np.array_equal(change, scores[key + "/realized"]), "local norm drift")
                for kind in ("raw", "lens"):
                    prefix = f"{key}/{i}/{kind}/"
                    ref = f"bypass/{baseline}/{i}/{kind}/"
                    row = {"relative": float(change.mean(dtype=np.float64))}
                    for field in ("gold", "space", "rival", "rival_id", "top", "ce", *MARGINS):
                        x = trace[prefix + field]
                        y = trace[ref + field]
                        if i == 28 and kind == "lens":
                            require(
                                np.array_equal(x, scores[key + "/" + field]), "final probe drift"
                            )
                        if side == "zero":
                            require(np.array_equal(x, y) and not change.any(), "bypass drift")
                        if field in MARGINS:
                            gain = trace[prefix + "delta_" + field]
                            require(np.array_equal(gain, x - y), "unpaired trace")
                            row[field] = float(x.mean(dtype=np.float64))
                            row["delta_" + field] = float(gain.mean(dtype=np.float64))
                            if i > 26:
                                previous = result[f"{key}/{i - 1}/{kind}"]["delta_" + field]
                                row["step_" + field] = row["delta_" + field] - previous
                    result[prefix.rstrip("/")] = row
    return result
