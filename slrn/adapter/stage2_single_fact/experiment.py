"""One retained pass, a shrinking wall budget and a fresh recount from disk."""

import json
import time

import numpy as np
import torch

from ..bench import require
from ..direct_panel.experiment import peaks
from ..s1_data import BATCH
from ..stage0 import save, sha
from ..stage2_composition.experiment import fingerprint
from . import timing
from .audit import address, validate
from .inference import checks, evaluate
from .inputs import COUNT, LOADS
from .metrics import recount


def budget(seconds, remaining):
    done = len(seconds[16])
    require(all(len(seconds[n]) == done for n in LOADS), "incomplete matched batch")
    left = COUNT // BATCH - done
    per = {str(n): max(s[0], sum(s) / done) for n, s in seconds.items()}
    cost = 1.25 * (left * sum(per.values()) + 35)
    return {
        "batches_left": left,
        "batch_s": per,
        "with_margin_s": cost,
        "remaining_s": remaining,
        "admitted": cost <= remaining,
    }


def collect(out, manifest):
    records = {}
    for n in LOADS:
        parts = []
        for j in range(COUNT // BATCH):
            with np.load(out / f"bank-{n}-{j}.npz", allow_pickle=False) as archive:
                a = dict(archive)
            validate(a, manifest["loads"][str(n)][j * BATCH : (j + 1) * BATCH], n)
            for k, x in address(a).items():
                require(np.array_equal(a[k], x), "address recount drift")
            parts.append({k: x for k, x in a.items() if not k.endswith("/sha")})
        require(all(p.keys() == parts[0].keys() for p in parts), "missing fields")
        records[n] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return records


def bytes_used(value):
    if isinstance(value, dict):
        return sum(map(bytes_used, value.values()))
    if isinstance(value, torch.Tensor):
        return value.nbytes
    return sum(t.nbytes for t in value.parameters())


@torch.no_grad()
def run(model, head, probes, readers, panels, manifest, out, log, deadline):
    modules = {"head": head, **readers}
    initial = fingerprint(model, modules, probes)
    values = torch.tensor(manifest["values"], device=model.device)
    seconds = {n: [] for n in LOADS}
    files = {f: sha(out / f) for f in ("manifest.json", "plan.json")}
    timings = {}
    costs = []
    budgets = []

    def save_json(name, obj):
        save(out / name, obj)
        files[name] = sha(out / name)

    def batch(n, j, group):
        record, cost, cache = evaluate(model, head, probes, readers, group, values, n)
        record.update(address(record))
        cost["audit_bytes"] = sum(x.nbytes for x in record.values())
        name = f"bank-{n}-{j}.npz"
        np.savez(out / name, **record)
        files[name] = sha(out / name)
        validate(record, manifest["loads"][str(n)][j * BATCH : (j + 1) * BATCH], n)
        save_json(f"cost-{n}-{j}.json", cost)
        costs.append(dict(load=n, batch=j, **cost))
        return cache, record

    for j in range(COUNT // BATCH):
        for n in LOADS:
            group = panels[n][j * BATCH : (j + 1) * BATCH]
            (cache, record), elapsed = log.measure("evaluate", batch, n, j, group, rows=n, batch=j)
            seconds[n].append(elapsed)
            if j == 0:
                sites, keys, bank = cache
                log.measure(
                    "parity",
                    checks,
                    model,
                    head,
                    probes,
                    readers,
                    group,
                    log,
                    sites,
                    n,
                    record,
                    rows=n,
                )
                samples, _ = log.measure(
                    "timing",
                    timing.measure,
                    model,
                    probes["address"],
                    readers,
                    group,
                    keys,
                    bank,
                    rows=n,
                )
                save_json(f"timing-{n}.json", samples)
                timings[str(n)] = samples["summary"]
                del sites, keys, bank
            del cache, record
        state = budget(seconds, deadline - time.monotonic())
        state.update(
            peak=peaks(model.device),
            free=torch.cuda.mem_get_info()[0],
            observed_s={str(n): s[-1] for n, s in seconds.items()},
        )
        if j == 0:
            save_json("preflight.json", state)
        budgets.append(state)
        log.event("budget", "check", batch=j, **state)
        require(state["admitted"], "matched pass exceeds remaining time")
    require(initial == fingerprint(model, modules, probes), "frozen state drift")
    require(
        {p.name for p in out.glob("*.npz")} == {k for k in files if k.endswith(".npz")}
        and all(sha(out / k) == v for k, v in files.items()),
        "archive drift",
    )
    for n in LOADS:
        t = json.loads((out / f"timing-{n}.json").read_text())
        require(timing.summary(t["samples"]) == timings[str(n)], "timing recount drift")
    data, _ = log.measure("reload", collect, out, manifest)
    result, _ = log.measure("recount", recount, data)
    components = dict(
        backbone=bytes_used(model),
        probes=bytes_used(probes),
        writer_value=bytes_used(head.value),
        **{k: bytes_used(v) for k, v in modules.items()},
    )
    return dict(
        result,
        decision="stop_for_review",
        files=files,
        state_sha256=initial[1],
        budgets=budgets,
        timing_ms=timings,
        component_bytes=components,
        costs=costs,
        eval_s={str(n): s for n, s in seconds.items()},
        peak=peaks(model.device),
        questions_per_reader=COUNT * len(LOADS) * 8 * 4,
        frozen=True,
        parity=True,
        bypass=True,
        updates=0,
        teacher_calls=0,
    )
