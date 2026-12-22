"""One frozen replay barrier, followed by the paired interventions."""

import math

import torch

from ..addressing.polarity import ARMS
from ..bench import require
from ..direct_panel.experiment import peaks
from ..direct_panel.sites import PanelBridge, diagnostics
from ..h2_ridge.signals import inputs
from ..lm_read.experiment import frozen, load_projection
from ..lm_read.model import encode, replay
from ..site_scale.capture import at_head, read
from ..stage0 import sha
from .assignment import assign
from .capture import Panel, parent
from .metrics import recount
from .protocol import MAX_BYTES


def projections(model, site, source, arm, check):
    def load(root, name, scale):
        b = load_projection(root, name, PanelBridge(model, "linear"))
        b.scale = scale
        return b

    d = load(site, arm + "-H2", check["scale"])
    r = load(source, arm + "-RR", check["scale"])
    matched = load(site, arm + "-H2", check["norm_check"]["scale"])
    require(torch.equal(d.weight, matched.weight), "matched projection drift")
    return {"DD": d, "DR": d, "RD": r, "RR": r, "DRM": matched}


def verify_reads(banks, sets, h, head, probe, arm, old, prior, bridges):
    signals, errors = {}, {}
    for k in ("calibration", "dev"):
        signals[k], errors[k] = inputs(banks[k], head, probe, sets[k])
        require(errors[k] == prior["errors"][k], "read drift")
    dev = signals["dev"]
    drift = replay(sets["dev"], arm, dev["R"], probe, old)
    require(drift == prior["anchor_drift"], "classifier drift")
    norms = {
        c: diagnostics(b, h, signals["calibration"][c[1]]["original"]) for c, b in bridges.items()
    }
    mult = norms["DD"]["scaled_norm"] / norms["DR"]["scaled_norm"]
    require(
        math.isclose(mult, prior["norm_check"]["multiplier"], rel_tol=1e-5)
        and math.isclose(bridges["DRM"].scale, bridges["DR"].scale * mult, rel_tol=1e-5)
        and math.isclose(norms["DD"]["scaled_norm"], norms["DRM"]["scaled_norm"], rel_tol=1e-5),
        "calibration drift",
    )
    return dev, {
        "errors": errors,
        "anchor_drift": drift,
        "norms": norms,
        "multiplier": mult,
        "scales": {k: b.scale for k, b in bridges.items()},
    }


@torch.no_grad()
def generate(
    model, heads, probes, old, sets, writers, values, out, log, ridge, panel, site, source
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
    signals, checks = {}, {}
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
    require(
        ctx.passes == 61
        and sum(map(len, ctx.verified.values())) == 392
        and frozen(model, modules, probes) == start,
        "incomplete baseline",
    )
    log.event("baseline", "verified", dev=ctx.passes)
    bank = banks["dev"]
    ctx.archive(
        "address",
        {
            "C": bank.keys.cpu().numpy(),
            "q": bank.query.cpu().numpy(),
            "permutation": shared["permutation"],
        },
    )
    results = {}
    for a in ARMS:
        (extra, info, raw), _ = log.measure(
            "assignment",
            assign,
            bank,
            heads[a],
            probes[a]["v_mean"],
            sets["dev"],
            signals[a],
            arm=a,
        )
        checks[a]["assignment"] = info
        ctx.archive(a + "-reads", raw)
        new = ctx.evaluate(a, bridges[a], signals[a], extra)
        results[a], _ = log.measure("recount", recount, shared, parent(site, source, a), new, arm=a)
        require(frozen(model, modules, probes) == start, "frozen tensor drift")
    size = sum((out / k).stat().st_size for k in ctx.files)
    require(
        len(set(ctx.files)) == 19 and size < MAX_BYTES and ctx.passes == 100, "unexpected workload"
    )
    peak = peaks(model.device)
    return {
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
