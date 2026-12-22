"""One fixed bridge per head, a targeted replay barrier and three matched readers."""

import torch

from ..addressing.polarity import ARMS
from ..bench import require
from ..direct_panel.experiment import peaks
from ..direct_panel.sites import PanelBridge
from ..h2_assignment.capture import Panel
from ..h2_assignment.protocol import MAX_BYTES
from ..h2_interference.experiment import arrays, verify_parent
from ..h2_interference.reads import replace_row
from ..lm_read.experiment import frozen, load_projection
from ..lm_read.model import encode
from ..site_scale.capture import at_head, read, replay
from ..stage0 import sha
from .capture import pack, score, unpack, verify, zero
from .metrics import recount
from .reads import budget, calibrate, kv, lookup, prepare, ridge, states


def evaluate(ctx, a, b, bank, queries, weights, rows, state, site):
    new, errors = {}, {}
    for mode, q in queries.items():
        w = weights[mode]
        for reader in ("T", "hard", "soft"):
            key = reader + "-" + mode
            name = a + "-" + key
            if reader == "T":
                if mode == "clean":
                    continue
                signals, errors[mode] = ridge(bank.keys, q, rows, state)
            else:
                signals = lookup(reader, w, rows)
                if mode == "clean":
                    zero(
                        ctx,
                        name,
                        b,
                        kv(reader, w["own"][reader], torch.zeros_like(rows["original"])),
                    )
            data = score(ctx, name, b, signals)
            if key == "hard-clean":
                # When content retrieval is exact, verify the aligned controls too.
                target = torch.as_tensor(ctx.shared["target"], device=q.device)
                if torch.equal(w["own"]["hard"], target):
                    ref = read(site / (a + "-H2.npz"))
                    clean = {
                        k.replace("original/", "236/"): x
                        for k, x in data.items()
                        if k.split("/")[0] in ("original", "wrong", "edited")
                    }
                    replay(clean, ref)
            saved = ctx.archive(name, pack(data))
            replay(data, unpack(saved))
            new[key] = saved
    return new, errors


@torch.no_grad()
def generate(
    model,
    heads,
    probes,
    sets,
    writers,
    values,
    out,
    log,
    prior,
    panel,
    site,
    assignment,
    interference,
    sensitivity,
):
    bridges = {}
    for a in ARMS:
        b = load_projection(site, a + "-H2", PanelBridge(model, "linear"))
        b.scale = prior["checks"][a]["scale"]
        bridges[a] = b
    modules = heads | {a + "-H2": b for a, b in bridges.items()}
    start = frozen(model, modules, probes)
    banks = {}
    for k in ("calibration", "dev"):
        banks[k], _ = log.measure(
            "cache", encode, model, probes["address"], sets[k], writers[k], k == "dev", log, split=k
        )
    bank = banks["dev"]
    questions, _ = log.measure("prefix", at_head, model, bank.questions, split="dev")
    shared = read(panel / "dev.npz")
    ctx = Panel(model, questions, sets["dev"], values, out, log, shared, {}, [])
    ctx.verify_shared()
    verify_parent(
        ctx,
        assignment,
        "address",
        arrays({"C": bank.keys, "q": bank.query}) | {"permutation": shared["permutation"]},
    )
    target = torch.as_tensor(shared["target"], device=bank.keys.device, dtype=torch.long)
    edit = target[
        torch.arange(len(target), device=target.device),
        torch.as_tensor(shared["change"], device=target.device),
    ]
    roots = (site, assignment, interference, sensitivity)
    rows, state, checks, baseline = {}, {}, {}, {}
    for a in ARMS:
        v = {k: heads[a].value(x.float()) - probes[a]["v_mean"] for k, x in bank.values.items()}
        v["row"] = replace_row(v["original"], v["edited"], edit)
        rows[a] = v
        state[a] = states(bank.keys, v)
        baseline[a], err = verify(ctx, a, bank, bridges[a], v, state[a], target, roots)
        checks[a] = {
            "clean": err,
            "state_bytes": budget(bank.keys, v["original"]),
            "scale": bridges[a].scale,
        }
    require(
        ctx.passes == 31
        and sum(map(len, ctx.verified.values())) == 240
        and frozen(model, modules, probes) == start,
        "incomplete baseline",
    )
    log.event("baseline", "verified", dev=ctx.passes)
    cal = banks["calibration"]
    fit, _ = log.measure("temperature", calibrate, cal.keys, cal.query)
    (queries, weights, raw, info), _ = log.measure(
        "queries", prepare, bank.keys, bank.query, fit, target
    )
    raw["calibration/dots"] = cal.query @ cal.keys.mT
    ctx.archive("address", arrays(raw))
    results = {}
    for a in ARMS:
        new, checks[a]["perturbed"] = evaluate(
            ctx, a, bridges[a], bank, queries, weights, rows[a], state[a], site
        )
        results[a], _ = log.measure("recount", recount, shared, baseline[a], new, arm=a)
        require(frozen(model, modules, probes) == start, "frozen tensor drift")
    size = sum((out / k).stat().st_size for k in ctx.files)
    require(
        len(set(ctx.files)) == 25
        and size < MAX_BYTES
        and ctx.passes == 157
        and sum(map(len, ctx.verified.values())) == 276,
        "unexpected workload",
    )
    peak = peaks(model.device)
    return {
        "temperature": fit,
        "address": info,
        "decision": "stop_for_review",
        "diagnostic_only": True,
        "baseline_verified": True,
        "frozen": True,
        "updates": 0,
        "train_passes": 0,
        "dev_passes": ctx.passes,
        "questions": int(shared["y"].size),
        "changed": int((shared["y"] != shared["z"]).sum()),
        "calibration_questions": len(sets["calibration"]) * 8,
        "files": {k: sha(out / k) for k in ctx.files},
        "artifact_bytes": size,
        "replay_sha256": ctx.verified,
        "checks": checks,
        "results": results,
        "peak_allocated": peak["allocated"],
        "peak_reserved": peak["reserved"],
        "cache_bytes": {k: b.nbytes() for k, b in banks.items()},
    }
