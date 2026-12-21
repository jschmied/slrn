"""One fixed development screen with shared frozen features. No test split."""

import json
import math

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from .bench import require
from .s1_data import CAP, EXTENDED_CAP, batches
from .s1_metrics import arrays, binding_nll, bounds, records, select, summary
from .s1_model import CANDIDATES, DIAGNOSTICS, cache, calibrated, logits
from .stage0 import save, sha


def optimizer(adapter):
    groups = [
        {
            "params": [p for p in adapter.parameters() if (p.ndim == 2) == matrix],
            "weight_decay": 0.01 if matrix else 0.0,
        }
        for matrix in (True, False)
    ]
    return torch.optim.AdamW(groups, lr=0.001, betas=(0.9, 0.999), eps=1e-8)


def labels(cases, values):
    return values[torch.tensor([c.row.targets for c in cases], device=values.device)].flatten()


def gradients(adapter):
    norms = {}
    for name, p in adapter.named_parameters():
        require(p.grad is not None, f"detached {name}")
        norms[name] = p.grad.norm()
    return dict(zip(norms, torch.stack(list(norms.values())).tolist(), strict=True))


def update(model, adapter, opt, features, target, step, steps):
    lr = 0.0005 * (1 + math.cos(math.pi * step / steps))
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(
        logits(model, features.questions, adapter, adapter.state(features)), target
    )
    loss.backward()
    norms = gradients(adapter)
    require(math.isfinite(loss.item()) and all(map(math.isfinite, norms.values())), "invalid step")
    opt.step()
    require(
        torch.stack([p.detach().norm() for p in adapter.parameters()]).isfinite().all().item(),
        "invalid parameters",
    )
    return {"step": step + 1, "lr": lr, "loss": loss.item(), "gradients": norms}


@torch.no_grad()
def evaluate(model, adapter, features, cases, values, variants):
    results = {v: [] for v in variants}
    for f, group in zip(features, batches(cases), strict=True):
        original = adapter.state(f) if adapter is not None else None
        for variant in variants:
            if variant == "off":
                require(adapter is None, "off must bypass adapter")
                state = None
            elif variant == "shuffle":
                state = (
                    original.reshape(len(group) // 2, 2, *original.shape[1:])
                    .flip(1)
                    .reshape_as(original)
                )
            elif variant == "original":
                state = original
            else:
                state = adapter.state(f, variant)
            x = logits(model, f.questions, adapter, state)
            results[variant].extend(records(x, group, values, variant))
    return results


def screen(model, sets, values, out, cap=CAP):
    require(cap in (CAP, EXTENDED_CAP), "unregistered budget")
    extended = cap == EXTENDED_CAP
    calibration = [cache(model, b) for b in batches(sets["calibration"])]
    train = [(cache(model, b), labels(b, values)) for b in batches(sets["train"])]
    dev = sets["dev"]
    features = [cache(model, b, True) for b in batches(dev)]
    retained = sum(f.nbytes() for f in calibration + features) + sum(f.nbytes() for f, _ in train)
    off = evaluate(model, None, features, dev, values, ["off"])
    save(out / "off.json", off)
    reports = {}

    def fit(candidate, diagnostic=None):
        key = diagnostic or candidate
        adapter, init = calibrated(model, calibration, candidate, diagnostic)
        opt = optimizer(adapter)
        report = {"candidate": candidate, "diagnostic": diagnostic, "init": init}
        log = out / f"{key}.jsonl"
        with log.open("x") as stream:
            for i, (f, target) in enumerate(train):
                step = update(model, adapter, opt, f, target, i, len(train))
                print(json.dumps(step, allow_nan=False), file=stream, flush=True)
                if diagnostic is None and i + 1 == len(train) // 2:
                    variants = ["original", "wrong", "shuffle"] if extended else ["original"]
                    mid = evaluate(model, adapter, features, dev, values, variants)
                    if extended:
                        report["midpoint_step"] = i + 1
                        report["binding_nll"] = {"midpoint": binding_nll(dev, mid)}
                    save(out / f"{key}-mid.json", mid)
                    report["midpoint_nll"] = float(
                        arrays(dev, mid["original"], "restricted")[1].mean()
                    )
                    report["mid_sha256"] = sha(out / f"{key}-mid.json")
        weights = out / f"{key}.safetensors"
        save_file(adapter.state_dict(), weights, metadata={"scale": str(adapter.scale)})
        variants = ["original", "edited"]
        if diagnostic is None:
            variants.extend(["wrong", "shuffle"])
        result = evaluate(model, adapter, features, dev, values, variants)
        path = out / f"{key}-predictions.json"
        save(path, result)
        if diagnostic is None:
            if extended:
                report["binding_nll"]["final"] = binding_nll(dev, result)
            result.update(off)
            report["gate"] = bounds(dev, result)
        for space in ("restricted", "full"):
            report[space] = summary(dev, result, values.tolist(), space)
        report.update(
            log_sha256=sha(log), weights_sha256=sha(weights), predictions_sha256=sha(path)
        )
        save(out / f"{key}.json", report)
        reports[key] = report

    for candidate in CANDIDATES:
        fit(candidate)
    decision = select(reports, cap)
    if decision in CANDIDATES:
        for diagnostic in DIAGNOSTICS:
            fit(decision, diagnostic)
    return {
        "arms": reports,
        "decision": decision,
        "off_sha256": sha(out / "off.json"),
        "cache_bytes": retained,
    }
