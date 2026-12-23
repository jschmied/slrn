"""Adapt only an independent copy of the pinned readout matrix."""

import json
import math
from time import monotonic

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from ..bench import require
from ..s1_fit import optimizer
from ..stage2.bridge import read
from ..stage2_h2.bridge import rate
from ..stage2_joint_readout.fit import CAP, STEPS, selection
from ..stage2_readout_fit.fit import warm_start, weight_pin
from ..stage2_single_fact.inference import fence, store
from ..stage2_value_position.inference import digest_arrays

FITS = "AIJP"


def backward(model, bridge, batch, source, masks, i):
    """Accumulate each source at the same weights. The caller steps AdamW once."""
    parts = "AI" if source == "P" else source
    components = {}
    for v in parts:
        signal = selection(v, masks, i, batch.signals)
        logits, _ = read(model, batch.paths["L"], "L", bridge, signal)
        loss = F.cross_entropy(logits, batch.gold.flatten())
        require(torch.isfinite(loss), "nonfinite CE")
        (loss / len(parts)).backward()
        components[v] = {
            "loss": loss.item(),
            "labels": batch.gold.numel(),
            "signal_sha256": digest_arrays(store(signal)).tobytes().hex(),
            "labels_sha256": digest_arrays(store(batch.gold)).tobytes().hex(),
        }
        del logits, loss
    return components


def optimize(model, original, source, train, masks, out, deadline):
    require(source in FITS and len(source) == 1 and len(train) == 16, "fit schedule")
    site = "L"
    name = f"L-{source}"
    torch.manual_seed(137)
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
            components = backward(model, bridge, b, source, masks, i)
            loss = math.fsum(t["loss"] for t in components.values()) / len(components)
            grad = w.grad.norm().item()
            require(
                math.isfinite(grad) and grad > 0 and math.isfinite(loss), "invalid gradient or loss"
            )
            opt.step()
            require(torch.isfinite(w).all(), "nonfinite weights")
            fence(device)
            elapsed = monotonic() - start
            rec = {
                "step": i + 1,
                "pass_index": i // 16,
                "components": components,
                "batch": j,
                "lr": lr,
                "loss": loss,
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
        "labels": sum(v["labels"] for t in rows for v in t["components"].values()),
        "pass_loss": [
            math.fsum(t["loss"] for t in rows[j : j + 16]) / 16 for j in range(0, STEPS, 16)
        ],
        "relative_l2": float((w - original.weight).norm() / original.weight.norm()),
        "seconds": seconds,
        "cuda_event_s": event_s,
    }
