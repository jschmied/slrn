"""Reproduce the 70 parent scores before any intervention."""

import torch

from ..addressing.polarity import ARMS
from ..bench import require
from ..direct_panel.experiment import peaks
from ..h2_assignment.capture import Panel, parent, rename
from ..h2_assignment.experiment import projections, verify_reads
from ..h2_assignment.protocol import CONTROLS, MAX_BYTES
from ..lm_read.experiment import frozen
from ..lm_read.model import encode
from ..site_scale.capture import at_head, read, replay
from ..stage0 import sha
from .metrics import recount
from .protocol import CELLS, CONDITIONS
from .reads import calibrate, geometry, intervene


def arrays(data):
    return {k: x.cpu().numpy() for k, x in data.items()}


def verify_parent(ctx, assignment, name, raw):
    ctx.verified[name] = replay(
        {"index": ctx.shared["index"], **raw}, read(assignment / (name + ".npz"))
    )


def evaluate(ctx, arm, bridges, row, low):
    saved = {}
    for c in CELLS:
        name = arm + "-" + c
        b = bridges[c]
        data = {}
        lower = c.startswith("L")
        if lower:
            zero = ctx.score(name, "zero", b, low["zero"])
            ctx.verified[name + "-zero"] = replay(rename(zero, "off"), ctx.shared)
            for k in CONDITIONS[:-1]:
                data.update(ctx.score(name, k, b, low[k]))
        # The target for both counterfactuals is the edited answer.
        score = ctx.score(name + "-row", "edited", b, low["row"] if lower else row)
        saved[c] = ctx.archive(name, data | rename(score, "row"))
    return saved


@torch.no_grad()
def generate(
    model,
    heads,
    probes,
    old,
    sets,
    writers,
    values,
    out,
    log,
    ridge,
    panel,
    site,
    source,
    assignment,
):
    bridges = {a: projections(model, site, source, a, ridge["checks"][a]) for a in ARMS}
    modules = heads | {a + "-" + k: bridges[a][k] for a in ARMS for k in ("DD", "RR", "DRM")}
    start = frozen(model, modules, probes)
    banks, questions = {}, {}
    for k in ("calibration", "dev"):
        banks[k], _ = log.measure(
            "cache", encode, model, probes["address"], sets[k], writers[k], k == "dev", log, split=k
        )
        questions[k], _ = log.measure("prefix", at_head, model, banks[k].questions, split=k)
    h = torch.cat([q.delimiters() for q in questions["calibration"]])
    shared = read(panel / "dev.npz")
    ctx = Panel(model, questions["dev"], sets["dev"], values, out, log, shared, {}, [])
    ctx.verify_shared()
    bank = banks["dev"]
    verify_parent(
        ctx,
        assignment,
        "address",
        arrays({"C": bank.keys, "q": bank.query}) | {"permutation": shared["permutation"]},
    )
    signals, checks, rows = {}, {}, {}
    for a in ARMS:
        (signals[a], checks[a]), _ = log.measure(
            "reads",
            verify_reads,
            banks,
            sets,
            h,
            heads[a],
            probes[a],
            a,
            old,
            ridge["checks"][a],
            bridges[a],
            arm=a,
        )
        ctx.verify(a, bridges[a], signals[a], parent(site, source, a))
        rows[a] = {
            k: heads[a].value(v.float()) - probes[a]["v_mean"] for k, v in bank.values.items()
        }
        r = signals[a]["R"]
        verify_parent(
            ctx,
            assignment,
            a + "-reads",
            arrays({"U": rows[a]["original"], "original": r["original"]}),
        )
        controls = {}
        for k in CONTROLS:
            controls.update(ctx.score(a + "-DRM", k, bridges[a]["DRM"], r[k]))
        ctx.verified[a + "-DRM-controls"] = replay(
            {"index": shared["index"], **controls}, read(assignment / (a + "-DRM.npz"))
        )
    require(
        ctx.passes == 70
        and sum(map(len, ctx.verified.values())) == 462
        and frozen(model, modules, probes) == start,
        "incomplete baseline",
    )
    log.event("baseline", "verified", dev=ctx.passes)
    geo, info = geometry(bank, sets["dev"])
    ctx.archive("geometry", arrays(geo))
    results = {}
    for a in ARMS:
        b = bridges[a]
        checks[a]["lower"] = calibrate(
            banks["calibration"],
            heads[a],
            probes[a]["v_mean"],
            h,
            b,
            checks[a]["norms"]["DD"]["scaled_norm"],
        )
        matched = frozen(model, {"LDRM": b["LDRM"]}, {})
        (row, low, raw, errors), _ = log.measure(
            "intervene", intervene, bank, rows[a], geo, b, signals[a]["R"], arm=a
        )
        checks[a]["expansion"] = errors
        ctx.archive(a + "-reads", arrays(raw))
        new = evaluate(ctx, a, b, row, low)
        archived = {
            c: read(root / (a + "-" + c + ".npz"))
            for c, root in (("DR", source), ("RR", source), ("DRM", assignment))
        }
        results[a], _ = log.measure("recount", recount, shared, archived, new, arm=a)
        require(
            frozen(model, modules, probes) == start
            and frozen(model, {"LDRM": b["LDRM"]}, {}) == matched,
            "frozen tensor drift",
        )
    size = sum((out / k).stat().st_size for k in ctx.files)
    require(
        len(set(ctx.files)) == 22
        and size < MAX_BYTES
        and ctx.passes == 133
        and sum(map(len, ctx.verified.values())) == 516,
        "unexpected workload",
    )
    peak = peaks(model.device)
    return {
        "geometry": info,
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
