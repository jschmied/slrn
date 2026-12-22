"""Two sequential fits. Preflight uses training inputs and performs no update."""

import json
import math
import time
from hashlib import sha256

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from ..bench import require
from ..direct_panel.experiment import peaks
from ..direct_panel.sites import verify
from ..lm_read.experiment import frozen
from ..s1_data import BATCH, batches
from ..s1_fit import labels, optimizer
from ..stage0 import save, sha
from ..stage2.bridge import panel, read
from ..stage2.inputs import teacher
from ..stage2_fresh.inputs import COUNT
from ..stage2_fresh.protocol import RATIO
from ..stage2_h2.bridge import Relative, rate
from .metrics import FITS, recount
from .trace import measure, summarize

TEACHER = "adb5ffa37651e0483691c50692279631acbd60bfa736dc227879f944c583a0c5"
STEPS = 256
N = COUNT // BATCH


def backward(model, bank, b, y, target):
    q = bank.questions["L"][0]
    logits, h = read(model, q, "L", b, bank.signals["original"])
    ce = F.cross_entropy(logits, y)
    align = ce.new_zeros(())
    if target is not None:
        require(not target.requires_grad and target.shape == h.shape, "teacher boundary")
        align = (1 - F.cosine_similarity(h.float(), target.float(), dim=-1)).mean()
    total = ce + align
    total.backward()
    gradient = b.weight.grad.norm().item()
    require(torch.isfinite(total) and math.isfinite(gradient) and gradient > 0, "invalid update")
    return {"ce": ce.item(), "alignment": align.item(), "total": total.item(), "gradient": gradient}


def budget(cache_s, teacher_s, step_s, score_s, remaining, done=0):
    # Recheck after the training cache and teacher are complete, at each fit's step 16.
    costs = {
        "dev_cache": N * cache_s,
        "scoring_and_traces": N * score_s,
        "training": (2 * STEPS - done) * step_s,
        "recount_and_io": 30.0,
    }
    if not done:
        costs.update(train_cache=(N - 1) * cache_s, teacher=(N - 1) * teacher_s)
    estimate = sum(costs.values()) * 1.25
    return {
        "costs": costs,
        "with_margin_s": estimate,
        "remaining_s": remaining,
        "retained": done,
        "admitted": estimate <= remaining,
    }


def preflight(model, bank, group, values, readers, first, cache_s, teacher_s, out, log, deadline):
    q = bank.questions["L"][0]
    v = bank.signals["original"]
    y = labels(group, values)
    new = values[torch.tensor([c.targets("edited") for c in group], device=model.device)]
    checks = verify(model, "L", readers["L"], q, v, group, values)
    with torch.no_grad():
        a, _ = read(model, q, "L", readers["L"], v)
        b, _ = read(model, q, "L", readers["L-D"], v)
        require(torch.equal(a, b), "initial logits differ")
        del a, b
    seconds = []
    for arm in FITS:
        bridge = readers[arm]
        _, elapsed = log.measure(
            "gradient", backward, model, bank, bridge, y, first if arm == "L-D" else None, arm=arm
        )
        bridge.zero_grad(set_to_none=True)
        seconds.append(elapsed)
    _, score_s = log.measure("score_and_trace", measure, model, bank, readers, values, y, new)
    # Include optimizer allowance before actual retained steps are available.
    cost = budget(cache_s, teacher_s, max(seconds) * 1.25, score_s, deadline - time.monotonic())
    save(
        out / "preflight.json",
        dict(
            cost,
            checks=checks,
            initial_logits_equal=True,
            cache_s=cache_s,
            teacher_s=teacher_s,
            backward_s=seconds,
            score_s=score_s,
            peak=peaks(model.device),
        ),
    )
    require(cost["admitted"], "preflight cost exceeds remaining time")
    return score_s


def optimize(model, arm, b, train, ys, targets, out, cache_s, score_s, deadline):
    require((targets is not None) == (arm == "L-D"), "teacher scope")
    torch.manual_seed(61)
    opt = optimizer(b)
    rows = []
    with (out / (arm + ".jsonl")).open("x") as stream:
        start = time.monotonic()
        for i in range(STEPS):
            j = i % N
            lr = rate("C", i)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            row = backward(model, train[j], b, ys[j], None if targets is None else targets[j])
            row.update(step=i + 1, lr=lr, batch=j)
            opt.step()
            require(torch.isfinite(b.weight).all(), "weight drift")
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            if i == 15:
                step_s = (time.monotonic() - start) / 16
                done = 16 + FITS.index(arm) * STEPS
                check = budget(cache_s, 0, step_s, score_s, deadline - time.monotonic(), done)
                save(out / (arm + "-measured.json"), dict(check, step_s=step_s))
                require(check["admitted"], "optimizer cost exceeds remaining time")
    require(math.isclose(math.fsum(r["lr"] for r in rows), 0.130, abs_tol=1e-14), "rate mass")
    require(
        rows == list(map(json.loads, (out / (arm + ".jsonl")).read_text().splitlines())),
        "log drift",
    )
    b.zero_grad(set_to_none=True)
    b.eval().requires_grad_(False)
    save_file({"weight": b.weight.detach().cpu()}, out / (arm + ".safetensors"))
    return {
        "steps": len(rows),
        "labels": len(rows) * BATCH * 8,
        "parameters": b.weight.numel(),
        "min_gradient": min(r["gradient"] for r in rows),
        "max_gradient": max(r["gradient"] for r in rows),
    }


def store(out, name, data):
    require(all(np.isfinite(v).all() for v in data.values()), "nonfinite archive")
    np.savez_compressed(out / name, **data)
    with np.load(out / name, allow_pickle=False) as archive:
        stored = dict(archive)
    require(
        data.keys() == stored.keys() and all(np.array_equal(v, stored[k]) for k, v in data.items()),
        "archive drift",
    )
    return stored


def combine(parts):
    require(
        len(parts) == N and all(row.keys() == parts[0].keys() for row in parts),
        "incomplete batches",
    )
    return {k: np.concatenate([row[k] for row in parts]) for k in parts[0]}


def run(model, head, probes, refs, sets, metadata, out, log, deadline):
    modules = {"head": head, **refs}
    start = frozen(model, modules, probes)
    readers = {}
    for arm in FITS:
        torch.manual_seed(61)
        b = Relative(model, RATIO)
        require(
            list(b.parameters()) == [b.weight] and b.weight.dtype == torch.float32,
            "parameter drift",
        )
        readers[arm] = b
    require(torch.equal(readers["L"].weight, readers["L-D"].weight), "init drift")
    readers.update(refs)
    values = torch.as_tensor(metadata["values"], device=model.device)
    payload = 2 * 16 * 2 * head.value.out_features

    def cache(split, j, controls):
        group, writers = sets[split]
        sl = slice(j * BATCH, (j + 1) * BATCH)
        bank, elapsed = log.measure(
            split + "_cache",
            panel,
            model,
            head,
            probes,
            group[sl],
            writers[sl],
            controls,
            log,
            batch=j,
        )
        slots = torch.tensor([c.history.queries for c in group[sl]], device=model.device)
        require(
            bank.payload == payload and torch.equal(bank.selected["own"], slots),
            "slot/payload drift",
        )
        return bank, elapsed

    groups = list(batches(sets["train"][0]))
    require(len(groups) == N and len(sets["dev"][0]) == COUNT, "incomplete histories")
    ys = [labels(g, values) for g in groups]
    first, cache_s = cache("train", 0, True)
    y, teacher_s = log.measure("teacher", teacher, model, groups[0], batch=0)
    score_s = preflight(
        model, first, groups[0], values, readers, y, cache_s, teacher_s, out, log, deadline
    )
    train, targets = [first], [y]
    train_s = cache_s
    for j in range(1, N):
        bank, elapsed = cache("train", j, False)
        train_s += elapsed
        train.append(bank)
    for j in range(1, N):
        target, elapsed = log.measure("teacher", teacher, model, groups[j], batch=j)
        teacher_s += elapsed
        targets.append(target)
    pin = sha256(torch.cat(targets).view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    require(pin == TEACHER, "teacher target drift")
    log.event("teacher", "pinned", sha256=pin, seconds=teacher_s)
    fits = {}
    for arm in FITS:
        fit, elapsed = log.measure(
            "optimize",
            optimize,
            model,
            arm,
            readers[arm],
            train,
            ys,
            targets if arm == "L-D" else None,
            out,
            cache_s,
            score_s,
            deadline,
            arm=arm,
        )
        fits[arm] = dict(fit, seconds=elapsed)
        require(start == frozen(model, modules, probes), "frozen state drift")
    data = dict(
        metadata,
        train_index=np.asarray([c.index for c in sets["train"][0]]),
        train_target=np.asarray([c.history.queries for c in sets["train"][0]]),
        train_selected=torch.cat([v.selected["own"] for v in train]).cpu().numpy(),
        train_gold=torch.stack(ys).reshape(-1, 8).cpu().numpy(),
    )
    require(
        np.array_equal(data["train_selected"], data["train_target"])
        and np.array_equal(data["train_index"], np.arange(COUNT)),
        "train order or slots changed",
    )
    del train, targets
    before = frozen(model, {"head": head, **readers}, probes)
    outputs, traces = [], []
    dev_s = measure_s = 0.0
    for j in range(N):
        bank, elapsed = cache("dev", j, True)
        dev_s += elapsed
        sl = slice(j * BATCH, (j + 1) * BATCH)
        gold, new = [
            torch.as_tensor(data[k][sl], device=model.device) for k in ("gold", "new_gold")
        ]
        (row, trace), elapsed = log.measure(
            "evaluate", measure, model, bank, readers, values, gold, new, batch=j
        )
        measure_s += elapsed
        row.update(
            selected=bank.selected["own"].cpu().numpy(),
            other_selected=bank.selected["other"].cpu().numpy(),
        )
        outputs.append(row)
        traces.append(trace)
    require(before == frozen(model, {"head": head, **readers}, probes), "evaluation state drift")
    scores = store(out, "scores.npz", {**data, **combine(outputs)})
    trace = store(out, "trace.npz", combine(traces))
    propagation = summarize(trace, scores)
    result = recount(scores)
    files = ["scores.npz", "trace.npz", "preflight.json", "H.jsonl"]
    for arm in FITS:
        files.extend(arm + s for s in (".jsonl", ".safetensors", "-measured.json"))
    return dict(
        result,
        propagation=propagation,
        fits=fits,
        frozen=True,
        bypass=True,
        updates=2 * STEPS,
        train_cache_s=train_s,
        teacher_s=teacher_s,
        teacher_sha256=pin,
        dev_cache_s=dev_s,
        scoring_s=measure_s,
        kv_bytes=payload,
        slot_hits=COUNT * 8,
        ratio=RATIO,
        peak=peaks(model.device),
        files={f: sha(out / f) for f in files},
    )
