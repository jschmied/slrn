"""One sequential preflight and matched development screen. No checkpoint selection."""

import json
import time
from hashlib import sha256

import numpy as np
import torch
from safetensors.torch import save_file

from ..bench import require
from ..direct_panel.experiment import peaks
from ..direct_panel.sites import forward, verify
from ..lm_read.experiment import frozen
from ..p3_load.inputs import metadata
from ..s1_data import BATCH, batches
from ..s1_fit import labels, optimizer
from ..stage0 import save, sha
from .bridge import SITES, calibrate, new_bridge, panel, read, score, update
from .inputs import teacher
from .metrics import ARMS, CHECKS, CONTROLS, recount


def forecast(cache_s, teacher_s, steps, eval_s):
    # A probe cache includes both extra writes, so this overprices train.
    seconds = {"features": 48 * cache_s, "recount_and_io": 20.0}
    for arm in ARMS:
        passes = 6 if arm == "KV" else len(CHECKS) + 5
        seconds[arm] = 16 * passes * eval_s[arm] + 64 * steps.get(arm, 0)
    seconds["C"] += 32 * teacher_s
    return seconds


def preflight(model, head, probes, sets, values, reference, out, log, deadline):
    cal, _ = log.measure(
        "calibration", panel, model, head, probes, *sets["calibration"], False, log
    )
    scales, ratios = calibrate(model, cal, reference.scale)
    cases, writers = (s[:BATCH] for s in sets["train"])
    probe, cache_s = log.measure("one_cache", panel, model, head, probes, cases, writers, True, log)
    targets, t = log.measure("one_teacher", teacher, model, cases)
    isolated = probe.questions["H"][0].delimiters().reshape_as(targets)
    distance = (targets.float() - isolated.float()).norm(dim=-1).mean().item()
    require(distance > 0, "teacher cannot see training prefix")
    checks, steps, eval_s = {}, {}, {}
    v = probe.signals["original"]
    gold = labels(cases, values)
    for arm in ARMS:
        site = SITES[arm]
        q = probe.questions[site][0]
        b = reference if arm == "KV" else new_bridge(model, scales[site])
        if arm != "KV":
            checks[arm] = verify(model, site, b, q, v, cases, values)
        with torch.no_grad():
            require(
                torch.equal(read(model, q, site, b, v)[0], forward(model, q, site, b, v)),
                "screen read drift",
            )
        _, eval_s[arm] = log.measure(
            "one_eval", score, model, probe, arm, b, "original", gold.view(-1, 8), arm=arm
        )
        if arm != "KV":
            checks[arm]["update"], steps[arm] = log.measure(
                "one_update",
                update,
                model,
                q,
                arm,
                b,
                v,
                gold,
                optimizer(b),
                0,
                targets if arm == "C" else None,
                arm=arm,
            )
    estimate = forecast(cache_s, t, steps, eval_s)
    remaining = deadline - time.monotonic()
    needed = sum(estimate.values()) * 1.25
    save(
        out / "preflight.json",
        {
            "ratios": ratios,
            "scales": scales,
            "checks": checks,
            "cache_s": cache_s,
            "teacher_s": t,
            "teacher_vs_isolated_l2": distance,
            "step_s": steps,
            "eval_s": eval_s,
            "estimate_s": estimate,
            "with_margin_s": needed,
            "remaining_s": remaining,
            "peak": peaks(model.device),
            "admitted": needed <= remaining,
        },
    )
    require(needed <= remaining, "preflight cost exceeds remaining time")
    return scales


def run(model, head, probes, sets, values, reference, out, log, deadline):
    modules = {"head": head, "reference": reference}
    start = frozen(model, modules, probes)
    scales = preflight(model, head, probes, sets, values, reference, out, log, deadline)
    require(frozen(model, modules, probes) == start, "preflight mutated frozen inputs")
    torch.manual_seed(61)
    train, train_s = log.measure(
        "train_cache", panel, model, head, probes, *sets["train"], False, log
    )
    dev, dev_s = log.measure("dev_cache", panel, model, head, probes, *sets["dev"], True, log)
    require(train.payload == dev.payload == 2 * 16 * 2 * head.value.out_features, "payload drift")
    groups = list(batches(sets["train"][0]))
    require(len(groups) == 32 and len(sets["dev"][0]) == 256, "screen layout")
    ys = [labels(g, values) for g in groups]
    vs = train.signals["original"].split(BATCH)
    data = metadata(sets["dev"][0], values)
    gold = values[torch.as_tensor(data["y"], device=model.device)]
    new = values[torch.as_tensor(data["edited"], device=model.device)]
    data.update(
        gold=gold.cpu().numpy(),
        new_gold=new.cpu().numpy(),
        selected=dev.selected["own"].cpu().numpy(),
        other_selected=dev.selected["other"].cpu().numpy(),
        train_index=np.array([c.index for c in sets["train"][0]]),
        train_selected=train.selected["own"].cpu().numpy(),
    )
    # Record the value labels of the actual selected slots for auditing
    # collisions. Neither these labels nor the true slot feed the reader.
    ids = data["values"]

    def assigned(rows, slots):
        return ids[np.take_along_axis(rows, slots, axis=1)]

    own = data["selected"]
    data["assigned"] = assigned(data["labels"], own)
    data["wrong_assigned"] = assigned(
        np.take_along_axis(data["labels"], data["permutation"], axis=1), own
    )
    data["shuffled_assigned"] = assigned(np.roll(data["labels"], 1, axis=1), own)
    data["other_assigned"] = assigned(
        data["labels"][np.arange(len(own)) ^ 1], data["other_selected"]
    )
    summaries = {}
    for arm in ARMS:
        torch.manual_seed(61)
        site = SITES[arm]
        b = reference if arm == "KV" else new_bridge(model, scales[site])
        params = sum(p.numel() for p in b.parameters() if p.requires_grad)
        require(params == (0 if arm == "KV" else b.weight.numel()), "parameter drift")
        began = time.monotonic()
        targets = []
        losses = []
        if arm == "C":
            for j, g in enumerate(groups):
                y, _ = log.measure("teacher", teacher, model, g, batch=j)
                targets.append(y)
        fit_start = time.monotonic()

        def evaluate(key, side, arm=arm, b=b):
            result, _ = log.measure(
                "score",
                score,
                model,
                dev,
                arm,
                b,
                side,
                new if side == "edited" else gold,
                arm=arm,
                condition=key,
            )
            for name, array in result.items():
                data[f"{arm}/{key}/{name}"] = array
            return {
                "ce": float(result["ce"].mean()),
                "top1": float(
                    (result["top"] == data["new_gold" if side == "edited" else "gold"]).mean()
                ),
            }

        curves = {"0": evaluate("0", "original")}
        if arm == "KV":
            for i in CHECKS[1:]:
                curves[str(i)] = curves["0"]
                for k in ("top", "ce"):
                    data[f"KV/{i}/{k}"] = data["KV/0/" + k]
        else:
            opt = optimizer(b)
            with (out / (arm + ".jsonl")).open("x") as f:
                for i in range(64):
                    j = i % 32
                    entry = update(
                        model,
                        train.questions[site][j],
                        arm,
                        b,
                        vs[j],
                        ys[j],
                        opt,
                        i,
                        targets[j] if targets else None,
                    )
                    losses.append(entry["ce"])
                    if i + 1 in CHECKS:
                        curves[str(i + 1)] = evaluate(str(i + 1), "original")
                        entry["dev"] = curves[str(i + 1)]
                    print(json.dumps(entry, allow_nan=False), file=f, flush=True)
            save_file({"weight": b.weight.detach().cpu()}, out / (arm + ".safetensors"))
        for k in ("edited", *CONTROLS):
            evaluate(k, k)
        require(frozen(model, modules, probes) == start, "frozen tensor drift")
        summaries[arm] = {
            "trainable": params,
            "train_labels": len(losses) * BATCH * 8,
            "train_ce": losses,
            "teacher_sha256": sha256(
                torch.cat(targets).view(torch.uint8).cpu().numpy().tobytes()
            ).hexdigest()
            if targets
            else None,
            "steps": 0 if arm == "KV" else 64,
            "scale": b.scale,
            "site": site,
            "teacher_s": fit_start - began if targets else 0.0,
            "elapsed_s": time.monotonic() - began,
            "dev": curves,
        }
    for k in ("ce", "top"):
        require(np.array_equal(data["B/0/" + k], data["C/0/" + k]), "B/C initialization drift")
        require(
            all(np.array_equal(data[a + "/zero/" + k], data["KV/zero/" + k]) for a in ARMS),
            "zero drift",
        )
    np.savez(out / "scores.npz", **data)
    with np.load(out / "scores.npz", allow_pickle=False) as archive:
        result = recount(dict(archive))
    files = ["scores.npz", "preflight.json"] + [
        a + s for a in "ABC" for s in (".jsonl", ".safetensors")
    ]
    return dict(
        result,
        arms=summaries,
        files={f: sha(out / f) for f in files},
        train_cache_s=train_s,
        dev_cache_s=dev_s,
        kv_bytes=dev.payload,
        peak=peaks(model.device),
        frozen=True,
    )
