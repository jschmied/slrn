"""Paired M4 metrics and auditable dense inference."""

import numpy as np
import torch

from data.m4 import CENTERS
from slrn.m4 import decide, first, inputs, intervals, trace


def summarize(panel, choices, answer, m):
    stop = panel.stop
    hit = choices == m
    length = choices.shape[1]
    end = np.where(hit.any(1), hit.argmax(1), length)
    t = np.arange(length)[None, :]
    active = (choices > 0) & (choices < m)
    intended = (panel.clean > 0) & (panel.clean < m) & (t < stop[:, None])
    idle = (panel.clean == 0) & (t < stop[:, None])
    correct = answer == panel.answer
    strict = (correct & (end == stop)).reshape(-1, 2).all(1)
    # Teacher-prefix detection even if a model would already have exited.
    right = (choices == panel.clean) & intended
    miss = end == length
    metrics = {
        "n": len(stop),
        "correct": int(correct.sum()),
        "accuracy": correct.mean().item(),
        "twin_accuracy": correct.reshape(-1, 2).all(1).mean().item(),
        "strict_pairs": int(strict.sum()),
        "strict_rate": strict.mean().item(),
        "opportunities": int(intended.sum()),
        "idle": int(idle.sum()),
        "recall": right.sum().item() / intended.sum().item(),
        "any_trigger": (active & intended).sum().item() / intended.sum().item(),
        "wrong_op": int((active & intended & ~right).sum()),
        "false_rate": (active & idle).sum().item() / idle.sum().item(),
        "early": int((end < stop).sum()),
        "exact": int((end == stop).sum()),
        "late": int(((end > stop) & ~miss).sum()),
        "miss": int(miss.sum()),
        "halt_mae": np.abs(end - stop).mean().item(),
        "consumed": int(np.minimum(end + 1, length).sum()),
        "executed": int((active & (t < end[:, None])).sum()),
    }
    return metrics, strict


def paired(a, b, seed):
    # Resample whole twin pairs. Multinomial is the exact empirical draw
    # distribution for paired differences in {-1, 0, 1}.
    delta = a.astype(int) - b.astype(int)
    counts = np.bincount(delta + 1, minlength=3)
    draw = np.random.default_rng(seed).multinomial(len(a), counts / len(a), size=10000)
    low, high = np.quantile((draw[:, 2] - draw[:, 0]) / len(a), [0.025, 0.975])
    return {
        "n": len(a),
        "win": int(counts[2]),
        "loss": int(counts[0]),
        "delta": delta.mean().item(),
        "low": float(low),
        "high": float(high),
    }


def predict(lane, table, x, decision, m):
    end = first(decision, m)
    weights = (decision[..., None] == torch.arange(1, m, device=decision.device)).float()
    path = trace(lane, table, x, weights)
    chosen = path[torch.arange(len(path), device=path.device), end]
    return lane.head(chosen.flatten(1)).argmax(-1)


@torch.no_grad()
def evaluate(task, lane, table, panel, nets, timed, seed):
    device = table.device
    x = inputs(panel, device)
    m = len(CENTERS[task])
    rows = {}
    raw = {}
    flags = {}

    def record(name, d, pred, seconds, gate):
        raw[name + "_action"] = d.cpu().numpy().astype(np.uint8)
        raw[name + "_pred"] = pred.cpu().numpy().astype(np.uint8)
        row, flags[name] = summarize(panel, raw[name + "_action"], raw[name + "_pred"], m)
        events = d.numel()
        row.update(
            dense_s=seconds,
            dense_events=events,
            dense_flops=events * (gate + 96 * (m - 1)) + len(d) * 24 * lane.head.out_features,
            ideal_sparse_flops=row["consumed"] * gate
            + 96 * row["executed"]
            + len(d) * 24 * lane.head.out_features,
        )
        rows[name] = row

    for name in ("clean", "observed"):
        d = torch.as_tensor(getattr(panel, name), device=device)
        pred, seconds = timed(lambda d=d: predict(lane, table, x, d, m))
        record(name, d, pred, seconds, 0)
    for name, net in nets.items():

        def infer(net=net):
            scores = net(x)
            d = decide(scores)
            return scores, d, predict(lane, table, x, d, m)

        (scores, d, pred), seconds = timed(infer)
        if not scores.isfinite().all():
            raise ValueError("nonfinite controller")
        record(name, d, pred, seconds, 12 * m)
        if net.arm == "grid":
            rows[name]["ticks"] = int(
                (16 * intervals(x.time, True)).sum(dtype=torch.float64).item()
            )
        if hasattr(net, "omega"):
            _, info = net.resonate(intervals(x.time, net.arm == "grid"), True)
            rows[name]["modes"] = info
        if net.arm == "fourier":
            rows[name].update(omega=net.freq.item(), phase=net.phase.item())
    # One matched-cost ceiling per regime. Compute and then replace gate
    # decisions, preserving the identical dense lane and head operations.
    for regime in ("bce", "answer"):

        def matched(regime=regime):
            d = decide(nets[regime + "_event"](x))
            d.copy_(torch.as_tensor(panel.clean, device=device))
            return d, predict(lane, table, x, d, m)

        (d, pred), seconds = timed(matched)
        name = regime + "_oracle"
        record(name, d, pred, seconds, 12 * m)
        if not np.array_equal(raw[name + "_pred"], raw["clean_pred"]):
            raise ValueError("oracle mismatch")
    comparisons = {}
    for regime in ("bce", "answer"):
        base = flags[regime + "_event"]
        comparisons[regime] = {
            arm: paired(base, flags[regime + "_" + arm], seed)
            for arm in ("fourier", "undamped_op", "grid", "scalar", "privileged")
        }
    return {"rows": rows, "paired": comparisons}, raw
