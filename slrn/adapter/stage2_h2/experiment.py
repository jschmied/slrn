"""One immutable cache and four sequential H2 fits. No extra optimizer steps."""

import json
import math
import time

import numpy as np
import torch
from safetensors.torch import save_file

from ..bench import require
from ..direct_panel.experiment import peaks
from ..direct_panel.sites import verify
from ..lm_read.experiment import frozen
from ..p3_load.inputs import metadata
from ..s1_data import BATCH, batches
from ..s1_fit import labels, optimizer
from ..stage0 import save, sha
from ..stage2.bridge import new_bridge, panel
from ..stage2_swap.protocol import PROBES
from .bridge import Relative, backward, calibration, score, step
from .metrics import recount
from .protocol import CHECKS, FITS, SIDES


def budget(seconds, eval_s, remaining, done=0):
    # 13 reader evaluations, each with 32 train batches and 6 x 16 dev.
    estimate = (1024 - done) * seconds + 13 * (32 + 16 * len(SIDES)) * eval_s + 30
    return {
        "remaining_s": remaining,
        "estimate_s": estimate,
        "with_margin_s": 1.25 * estimate,
        "admitted": 1.25 * estimate <= remaining,
    }


def preflight(model, train, cases, values, scale, ratio, out, log, deadline):
    group = cases[:BATCH]
    q = train.questions["H"][0]
    v = train.signals["original"][:BATCH]
    gold = labels(group, values)
    checks = {}
    for rule, b in [("N", new_bridge(model, scale)), ("F", Relative(model, ratio))]:
        check = verify(model, "H", b, q, v, group, values)
        _, seconds = log.measure("gradient", backward, model, q, b, v, gold, rule=rule)
        _, elapsed = log.measure(
            "measure_score",
            score,
            model,
            train,
            b,
            "original",
            labels(cases, values).view(-1, 8),
            values,
            rule=rule,
        )
        checks[rule] = dict(check, backward_s=seconds, batch_eval_s=elapsed / 32)
    eval_s = max(c["batch_eval_s"] for c in checks.values())
    cost = budget(
        max(c["backward_s"] for c in checks.values()), eval_s, deadline - time.monotonic()
    )
    save(out / "preflight.json", {**cost, "checks": checks, "peak": peaks(model.device)})
    require(cost["admitted"], "preflight cost exceeds remaining time")
    return eval_s


def inputs(sets, values, train, dev, old):
    cases = sets["train"][0]
    data = metadata(sets["dev"][0], values)
    data.update(
        gold=data["values"][data["y"]],
        new_gold=data["values"][data["edited"]],
        selected=dev.selected["own"].cpu().numpy(),
        other_selected=dev.selected["other"].cpu().numpy(),
        train_index=np.array([c.index for c in cases]),
        train_selected=train.selected["own"].cpu().numpy(),
    )
    for k, v in data.items():
        require(np.array_equal(v, old[k]), "screen input drift " + k)
    data["train_gold"] = labels(cases, values).view(-1, 8).cpu().numpy()
    data["train_target"] = np.array([c.history.queries for c in cases])
    require(
        np.array_equal(data["train_target"], data["train_selected"])
        and np.array_equal(data["target"], data["selected"]),
        "slot drift",
    )
    return data


def replay(key, data, old):
    for side in SIDES:
        condition = "64" if side == "original" else side
        for f in ("top", "ce"):
            require(
                np.array_equal(
                    data[f"{key}/{side}/{f}"],
                    old[f"{'A' if key == 'NC64' else key}/{condition}/{f}"],
                ),
                "screen score drift " + key + "/" + side + "/" + f,
            )


def evaluate(model, train, dev, values, bridge, key, data, old, log):
    for side in ("train", *SIDES):
        bank, which, target = (
            (train, "original", "train_gold")
            if side == "train"
            else (dev, side, "new_gold" if side == "edited" else "gold")
        )
        gold = torch.as_tensor(data[target], device=model.device)
        result, _ = log.measure(
            "score", score, model, bank, bridge, which, gold, values, reader=key, condition=side
        )
        for f, val in result.items():
            data[f"{key}/{side}/{f}"] = val
    for f in ("top", "ce"):
        require(np.array_equal(data[key + "/zero/" + f], old["KV/zero/" + f]), "zero drift")
    if key in ("NC64", "KV"):
        replay(key, data, old)
        arm = "A" if key == "NC64" else "KV"
        for f in PROBES:
            require(
                np.array_equal(data[key + "/original/" + f], old[arm + "/trace/" + f]),
                "trace drift " + key + "/" + f,
            )


def optimize(model, fit, b, train, ys, old, out, log, eval_s, deadline):
    opt = optimizer(b)
    rates = []
    vs = train.signals["original"].split(BATCH)
    with (out / (fit + ".jsonl")).open("x") as stream:
        for i in range(256):
            j = i % 32
            if i == 4:
                if model.device.type == "cuda":
                    torch.cuda.synchronize()
                start = time.monotonic()
            entry = step(model, train.questions["H"][j], b, vs[j], ys[j], opt, fit[1], i)
            rates.append(entry["lr"])
            print(json.dumps(entry, allow_nan=False), file=stream, flush=True)
            if fit == "NC" and i < 64:
                require(entry["ce"] == old["A_losses"][i], "native loss trajectory drift")
            if i == 15 and fit == "NC":
                if model.device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = (time.monotonic() - start) / 12
                check = budget(elapsed, eval_s, deadline - time.monotonic(), 16)
                save(out / "measured.json", dict(check, step_s=elapsed, retained=16))
                require(check["admitted"], "optimizer cost exceeds remaining time")
            if i + 1 in CHECKS:
                name = fit + str(i + 1)
                weight = b.weight.detach().cpu()
                if name == "NC64":
                    require(torch.equal(weight, old["A_weight"]), "native matrix drift")
                save_file({"weight": weight}, out / (name + ".safetensors"))
                log.event("checkpoint", "saved", reader=name, lr_sum=math.fsum(rates))
                yield name
    require(math.isclose(math.fsum(rates), 0.130, abs_tol=1e-14), "rate mass drift")


def run(model, head, probes, sets, values, reference, old, out, log, deadline):
    modules = {"head": head, "reference": reference}
    start = frozen(model, modules, probes)
    cal, _ = log.measure(
        "calibration", panel, model, head, probes, *sets["calibration"], False, log
    )
    ratios = calibration(reference, cal)
    save(out / "calibration.json", ratios)
    digest = sha(out / "calibration.json")
    log.event("calibration", "pinned", sha256=digest, median=ratios["median"])
    ratio = ratios["median"]
    del cal
    train, train_s = log.measure(
        "train_cache", panel, model, head, probes, *sets["train"], False, log
    )
    dev, dev_s = log.measure("dev_cache", panel, model, head, probes, *sets["dev"], True, log)
    require(train.payload == dev.payload == 2 * 16 * 2 * head.value.out_features, "payload drift")
    cases = sets["train"][0]
    require(len(cases) == 512 and len(sets["dev"][0]) == 256, "screen layout")
    data = inputs(sets, values, train, dev, old)
    ys = [labels(g, values) for g in batches(cases)]
    eval_s = preflight(model, train, cases, values, reference.scale, ratio, out, log, deadline)
    evaluate(model, train, dev, values, reference, "KV", data, old, log)
    init = None
    for fit in FITS:
        torch.manual_seed(61)
        b = new_bridge(model, reference.scale) if fit[0] == "N" else Relative(model, ratio)
        if init is None:
            init = b.weight.detach().clone()
        require(
            torch.equal(init, b.weight) and list(b.parameters()) == [b.weight],
            "initialization drift",
        )
        for key in optimize(model, fit, b, train, ys, old, out, log, eval_s, deadline):
            evaluate(model, train, dev, values, b, key, data, old, log)
            if fit[0] == "N":
                fixed = Relative(model, ratio)
                fixed.load_state_dict(b.state_dict(), strict=True)
                fixed.eval().requires_grad_(False)
                evaluate(model, train, dev, values, fixed, "R" + key[1:], data, old, log)
            require(frozen(model, modules, probes) == start, "frozen tensor drift")
    require(digest == sha(out / "calibration.json"), "calibration drift")
    require(all(np.isfinite(v).all() for v in data.values()), "invalid score archive")
    np.savez_compressed(out / "scores.npz", **data)
    with np.load(out / "scores.npz", allow_pickle=False) as archive:
        stored = dict(archive)
    require(
        data.keys() == stored.keys() and all(np.array_equal(data[k], stored[k]) for k in data),
        "archive drift",
    )
    files = [
        "scores.npz",
        "preflight.json",
        "measured.json",
        "calibration.json",
        *(fit + ".jsonl" for fit in FITS),
        *(fit + str(i) + ".safetensors" for fit in FITS for i in CHECKS),
    ]
    return dict(
        recount(stored),
        files={f: sha(out / f) for f in files},
        frozen=True,
        updates=1024,
        replayed=True,
        train_cache_s=train_s,
        dev_cache_s=dev_s,
        kv_bytes=dev.payload,
        ratio=ratio,
        peak=peaks(model.device),
    )
