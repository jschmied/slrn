"""Fresh from-scratch 256-step L readout fits (no warm-start from prior L)."""

import json
import math
from time import monotonic

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from ..bench import require
from ..s1_fit import optimizer
from ..stage2.bridge import read
from ..stage2_h2.bridge import Relative, rate
from ..stage2_readout_fit.fit import weight_pin
from ..stage2_single_fact.inference import fence
from .protocol import RATIO

STEPS = 256
FIT_SEED = 155
FIT_CAP_S = 60.0


def fresh_bridge(model):
    b = Relative(model, RATIO)
    require(
        list(b.parameters()) == [b.weight]
        and b.weight.dtype == torch.float32
        and b.weight.requires_grad,
        "fresh bridge parameter drift",
    )
    return b


def optimize(model, arm, paths_l, signals, golds, out, deadline, *, steps=STEPS, cap=FIT_CAP_S):
    n_batches = len(paths_l)
    require(n_batches > 0 and len(signals) == len(golds) == n_batches, "fit batch drift")
    torch.manual_seed(FIT_SEED)
    bridge = fresh_bridge(model)
    initial_pin = weight_pin(bridge)
    initial_w = bridge.weight.detach().clone()
    w = bridge.weight
    opt = optimizer(bridge)
    require(
        [id(p) for g in opt.param_groups for p in g["params"]] == [id(w)] and not opt.state,
        "optimizer scope",
    )
    rows = []
    device = model.device
    cuda = device.type == "cuda"
    if cuda:
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    path = out / f"{arm}.jsonl"
    with path.open("x") as stream:
        fence(device)
        start = monotonic()
        if cuda:
            begin.record()
        for i in range(steps):
            j = i % n_batches
            lr = rate("C", i)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            logits, _ = read(model, paths_l[j], "L", bridge, signals[j])
            ce = F.cross_entropy(logits, golds[j].flatten())
            require(torch.isfinite(ce), f"nonfinite CE {arm}")
            ce.backward()
            grad = w.grad.norm().item()
            require(math.isfinite(grad) and grad > 0, f"invalid gradient {arm}")
            opt.step()
            require(torch.isfinite(w).all(), f"nonfinite weight {arm}")
            fence(device)
            elapsed = monotonic() - start
            rec = {
                "step": i + 1,
                "pass_index": i // n_batches,
                "batch": j,
                "lr": lr,
                "loss": ce.item(),
                "gradient": grad,
                "labels": int(golds[j].numel()),
                "elapsed_s": elapsed,
            }
            rows.append(rec)
            print(json.dumps(rec, allow_nan=False), file=stream, flush=True)
            require(elapsed <= cap and monotonic() < deadline, f"fit deadline {arm}")
        if cuda:
            end.record()
        fence(device)
        seconds = monotonic() - start
    event_s = begin.elapsed_time(end) / 1000 if cuda else None
    if steps == STEPS:
        require(math.isclose(math.fsum(r["lr"] for r in rows), 0.130, abs_tol=1e-14), "lr mass")
    require(
        seconds <= cap and rows == list(map(json.loads, path.read_text().splitlines())),
        "fit log drift",
    )
    require(int(opt.state[w]["step"].item()) == steps, "step count")
    bridge.zero_grad(set_to_none=True)
    bridge.eval().requires_grad_(False)
    final = out / f"{arm}.safetensors"
    save_file({"weight": w.detach().cpu()}, final)
    saved = load_file(final, device="cpu")
    require(
        set(saved) == {"weight"}
        and saved["weight"].dtype == torch.float32
        and torch.equal(saved["weight"], w.cpu()),
        "saved weight drift",
    )
    require(not torch.equal(w, initial_w), "unchanged fit")
    pass_loss = [
        math.fsum(r["loss"] for r in rows[k : k + n_batches]) / min(n_batches, len(rows) - k)
        for k in range(0, len(rows), n_batches)
    ]
    return bridge, {
        "arm": arm,
        "initial": initial_pin,
        "final": weight_pin(bridge),
        "params": int(w.numel()),
        "steps": len(rows),
        "labels": sum(r["labels"] for r in rows),
        "pass_loss": pass_loss,
        "relative_l2": float((w - initial_w).norm() / initial_w.norm()),
        "seconds": seconds,
        "cuda_event_s": event_s,
    }
