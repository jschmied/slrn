"""E1a diagnostics, independent of the training objective."""

from time import perf_counter

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from data.dihedral import ORDERS
from data.e1 import WIDTH, generate, public

from .e1 import ARMS, CORES, build, decision, objective


def tensors(batch, device):
    return tuple(torch.as_tensor(x, device=device) for x in public(batch))


def timed(device, call):
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    result = call()
    if device == "cuda":
        torch.cuda.synchronize()
    return result, perf_counter() - start


def correct(logits, answer):
    top = logits.topk(2).values
    return (top[..., 0] > top[..., 1]) & (logits.argmax(-1) == answer)


def mean(mask):
    return mask.double().mean().item()


def scores(trace, batch, arm, records, forced=None, paired=False):
    """Charge early exits for all missing reads. Count any tied maximum as a miss."""
    device = records.device
    target = torch.as_tensor(batch.answer, device=device)
    length = torch.as_tensor(batch.lengths, device=device)
    rows = torch.arange(len(target), device=device)
    logits, step, miss = decision(trace)
    ok = correct(logits, target)
    result = {"n": len(ok), "accuracy": mean(ok)}
    if paired:
        left, right = ok.chunk(2)
        result["both_correct"] = mean(left & right)
    if step is None:
        return result
    route = torch.as_tensor(batch.route, device=device)
    read = trace.reads
    if arm in CORES:
        read = read @ records[:, :, :WIDTH].transpose(1, 2)
    indices = torch.arange(route.size(1), device=device)
    valid = route >= 0
    visited = indices < step[:, None]
    right = correct(read, route) & visited
    full = (right | ~valid).all(1)
    exact = (step == length) & ~miss
    result.update(
        cap_miss=mean(miss),
        stop_mae=mean((step - length).abs()),
        exact_stop=mean(exact),
        mean_steps=mean(step),
        route=mean(right[valid]),
        route_after_start=mean(right[valid & (indices > 0)]) if (length > 1).any() else None,
        route_by_step=[mean(r[v]) for r, v in zip(right.T, valid.T, strict=True) if v.any()],
        route_all=mean(full),
        joint=mean(full & exact & ok),
        oracle_time=mean(correct(trace.logits[rows, length - 1], target)),
        indexed_time=mean(correct(forced.logits[rows, length - 1], target)),
        indexed_learned_stop=mean(correct(decision(forced)[0], target)),
    )
    return result


@torch.no_grad()
def evaluate(arm, model, batch, device, paired=False):
    model.eval()
    x, query = tensors(batch, device)
    # Isolate autonomous evaluation from the instrumented and forced diagnostics.
    auto, wall = timed(device, lambda: model(x, query))
    forced = addressed = None
    if arm != "Transformer":
        trace = model(x, query, inspect=True)
        for actual, expected in zip(trace[:2], auto[:2], strict=True):
            if not torch.equal(actual, expected):
                raise ValueError("instrumentation drift")
        route = torch.as_tensor(batch.route, device=device)
        last = route.gather(1, torch.as_tensor(batch.lengths, device=device)[:, None] - 1)
        path = torch.where(route >= 0, route, last)
        forced = model(x, query, forced=path)
        if arm in CORES:
            addressed = model(x, query, addresses=path)
    else:
        trace = auto
    arrays = {**vars(batch), "logits": trace.logits.cpu().numpy()}
    if forced is not None:
        arrays.update(
            reads=trace.reads.cpu().numpy(),
            hazard=trace.hazard.cpu().numpy(),
            indexed_logits=forced.logits.cpu().numpy(),
            indexed_hazard=forced.hazard.cpu().numpy(),
        )
    if addressed is not None:
        arrays.update(
            key_logits=addressed.logits.cpu().numpy(), key_hazard=addressed.hazard.cpu().numpy()
        )
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("nonfinite evidence")
    stats = scores(trace, batch, arm, x, forced, paired)
    if addressed is not None:
        target = torch.as_tensor(batch.answer, device=device)
        last_step = torch.as_tensor(batch.lengths, device=device) - 1
        stats["key_time"] = mean(
            correct(addressed.logits[torch.arange(len(x), device=device), last_step], target)
        )
        stats["key_learned_stop"] = mean(correct(decision(addressed)[0], target))
    return dict(stats, forward_s=wall), arrays


def costs(law):
    """Charge dense contractions with math attention, including backward for training sizes."""
    counts = {}
    with torch.random.fork_rng(devices=[]), sdpa_kernel(SDPBackend.MATH):
        torch.random.default_generator.manual_seed(1701)
        for arm in ARMS:
            model = build(arm, 2 * ORDERS[law])
            shape = {}
            for k in (8, 12, 16, 32, 64):
                batch = generate(1234, law, 2, k)
                x, q = tensors(batch, "cpu")
                model.zero_grad(set_to_none=True)
                with FlopCounterMode(display=False) as counter:
                    trace = model(x, q)
                    row = {"forward": counter.get_total_flops() // 2}
                    if k <= 16:
                        objective(trace, torch.from_numpy(batch.answer)).backward()
                        row["train"] = counter.get_total_flops() // 2
                shape[str(k)] = row
            counts[arm] = {
                "parameters": sum(p.numel() for p in model.parameters()),
                "shapes": shape,
            }
    ref = counts["SO4x3"]
    for entry in counts.values():
        entry["within_budget"] = abs(entry["parameters"] / ref["parameters"] - 1) <= 0.05 and all(
            abs(value / ref["shapes"][k][field] - 1) <= 0.10
            for k, row in entry["shapes"].items()
            for field, value in row.items()
        )
    return counts
