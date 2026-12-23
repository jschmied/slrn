"""Adapt only an independent copy of the pinned readout matrix."""

import json
import math
from copy import deepcopy
from time import monotonic

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from ..bench import require
from ..s1_fit import optimizer
from ..stage2.bridge import read
from ..stage2_h2.bridge import rate
from ..stage2_single_fact.inference import fence, store
from ..stage2_value_position.inference import digest_arrays
from .inference import SITES

FITS = tuple((arm, source) for arm in SITES for source in "AI")
STEPS = 64
CAP = 15.0


def weight_pin(bridge):
    return digest_arrays(store(bridge.weight)).tobytes().hex()


@torch.no_grad()
def warm_start(model, original, site, batch):
    bridge = deepcopy(original)
    w = bridge.weight
    require(
        not original.training
        and not original.weight.requires_grad
        and len(list(bridge.parameters())) == 1
        and w.dtype == torch.float32
        and w.data_ptr() != original.weight.data_ptr()
        and torch.equal(w, original.weight),
        "warm start drift",
    )
    parity = {}
    for v in "AI":
        args = (model, batch.paths[site], site)
        old, _ = read(*args, original, batch.signals[v])
        new, _ = read(*args, bridge, batch.signals[v])
        require(torch.isfinite(new).all() and torch.equal(new, old), "warm logit drift")
        parity[v] = digest_arrays(store(new)).tobytes().hex()
    w.requires_grad_(True)
    return bridge, parity


def optimize(model, original, arm, source, train, out, deadline):
    require((arm, source) in FITS and len(train) == 16, "fit schedule")
    site = SITES[arm]
    name = f"{arm}-{source}"
    torch.manual_seed(131)
    bridge, parity = warm_start(model, original, site, train[0])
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
    path = out / (name + ".jsonl")
    with path.open("x") as stream:
        fence(device)
        start = monotonic()
        if cuda:
            begin.record()
        for i in range(STEPS):
            j = i % 16
            b = train[j]
            lr = rate("C", i)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            logits, _ = read(model, b.paths[site], site, bridge, b.signals[source])
            ce = F.cross_entropy(logits, b.gold.flatten())
            ce.backward()
            grad = w.grad.norm().item()
            require(
                math.isfinite(grad) and grad > 0 and torch.isfinite(ce), "invalid gradient or loss"
            )
            opt.step()
            require(torch.isfinite(w).all(), "nonfinite weights")
            fence(device)
            elapsed = monotonic() - start
            rec = {
                "step": i + 1,
                "batch": j,
                "lr": lr,
                "loss": ce.item(),
                "gradient": grad,
                "elapsed_s": elapsed,
            }
            rows.append(rec)
            print(json.dumps(rec, allow_nan=False), file=stream, flush=True)
            require(elapsed <= CAP and monotonic() < deadline, "fit deadline")
        if cuda:
            end.record()
        fence(device)
        seconds = monotonic() - start
    event_s = begin.elapsed_time(end) / 1000 if cuda else None
    require(
        seconds <= CAP and rows == list(map(json.loads, path.read_text().splitlines())),
        "fit time or log drift",
    )
    require(int(opt.state[w]["step"].item()) == STEPS, "step count")
    bridge.zero_grad(set_to_none=True)
    bridge.eval().requires_grad_(False)
    final = out / (name + ".safetensors")
    save_file({"weight": w.detach().cpu()}, final)
    saved = load_file(final, device="cpu")
    require(
        set(saved) == {"weight"}
        and saved["weight"].dtype == torch.float32
        and torch.equal(saved["weight"], w.cpu()),
        "saved weight drift",
    )
    require(not torch.equal(w, original.weight), "unchanged fit")
    return bridge, {
        "initial": weight_pin(original),
        "final": weight_pin(bridge),
        "parity": parity,
        "params": w.numel(),
        "steps": len(rows),
        "labels": sum(train[i % 16].gold.numel() for i in range(STEPS)),
        "pass_loss": [
            math.fsum(t["loss"] for t in rows[j : j + 16]) / 16 for j in range(0, STEPS, 16)
        ],
        "relative_l2": float((w - original.weight).norm() / original.weight.norm()),
        "seconds": seconds,
        "cuda_event_s": event_s,
    }
