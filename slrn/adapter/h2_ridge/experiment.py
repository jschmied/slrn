"""All DD replays and frozen DR substitutions precede the three new ridge fits."""

import math

import torch

from ..addressing.polarity import ARMS
from ..bench import require
from ..direct_panel.experiment import peaks
from ..direct_panel.sites import PanelBridge
from ..lm_read.experiment import frozen, load_projection
from ..stage0 import sha
from . import protocol as plan
from .capture import prepare
from .fit import fit
from .metrics import recount
from .signals import build, calibration, norm_check


def generate(
    model, heads, probes, old, sets, writers, values, out, log, direct, site_report, panel, site
):
    bridges = {}
    for arm in ARMS:
        b = load_projection(site, arm + "-H2", PanelBridge(model, "linear"))
        b.scale = site_report["fits"][arm + "-H2"]["scale"]
        bridges[arm] = b
    modules = heads | {a + "-DD": b for a, b in bridges.items()}
    start = frozen(model, modules, probes)
    ctx, geometry = prepare(model, sets, writers, values, probes["address"], out, log, panel, site)
    h = torch.cat([q.delimiters() for q in ctx.questions["calibration"]])
    reads, checks, dev, train = {}, {}, {}, {}
    for arm in ARMS:
        (signals, info), _ = log.measure(
            "reads",
            build,
            ctx.banks,
            sets,
            heads[arm],
            probes[arm],
            arm,
            old,
            direct["arms"][arm],
            arm=arm,
        )
        b = bridges[arm]
        ref = site_report["fits"][arm + "-H2"]
        info["scale"] = b.scale
        info["direct_weight_sha256"] = site_report["files"][arm + "-H2.safetensors"]
        info["direct_calibration"] = calibration(b, h, signals["calibration"])
        require(
            math.isclose(
                info["direct_calibration"]["D"]["ratio"],
                ref["final_calibration"]["ratio"],
                rel_tol=1e-5,
            ),
            "DD ratio drift",
        )
        dv, tr = ctx.verify_dd(arm, b, signals)
        dev[arm], train[arm] = {"DD": dv}, {"DD": tr}
        reads[arm], checks[arm] = signals, info
    require(ctx.dev_passes == 13 and ctx.train_passes == 3, "incomplete DD replay")
    log.event("baseline", "verified", dev=ctx.dev_passes, train=ctx.train_passes)
    for arm in ARMS:
        b = bridges[arm]
        signals = reads[arm]
        name = arm + "-DR"
        ctx.reset(name, b, signals)
        data = {"index": ctx.shared["index"]}
        evaluate = ctx.scoring(name, signals["dev"]["R"], data)
        # Capture the fixed-scalar primary conditions before the secondary pass.
        for key in (str(plan.STEPS[-1]), *plan.CONTROLS):
            evaluate(key, b)
        compact = ctx.train_score(name, b, signals["train"]["R"]["original"])
        checks[arm]["norm_check"] = norm_check(b, h, signals["calibration"], evaluate)
        require(b.scale == checks[arm]["scale"], "DR changed scalar")
        dev[arm]["DR"] = ctx.archive(name, data)
        train[arm]["DR"] = ctx.archive(name + "-train", compact)
    require(
        ctx.dev_passes == 31 and ctx.train_passes == 6 and frozen(model, modules, probes) == start,
        "incomplete frozen substitution",
    )
    log.event("substitution", "verified", dev=ctx.dev_passes, train=ctx.train_passes)
    results, fits = {}, {}
    for arm in ARMS:
        signals = reads[arm]
        name = arm + "-RR"
        data = {"index": ctx.shared["index"]}
        evaluate = ctx.scoring(name, signals["dev"]["R"], data)
        (b, info), elapsed = log.measure(
            "fit",
            fit,
            model,
            values,
            checks[arm]["scale"],
            h,
            signals["calibration"]["R"]["original"],
            ctx.questions["train"],
            signals["train"]["R"]["original"],
            sets["train"],
            out,
            log,
            name,
            evaluate,
            arm=arm,
        )
        ctx.files.extend([name + ".jsonl", name + ".safetensors"])
        require(b.scale == bridges[arm].scale, "fit changed scalar")
        checks[arm]["ridge_calibration"] = calibration(b, h, signals["calibration"])
        ctx.reset(name, b, signals)
        for cell, raw in (("RD", {"index": ctx.shared["index"]}), ("RR", data)):
            dev[arm][cell], train[arm][cell] = ctx.endpoint(arm + "-" + cell, b, signals, raw)
        info["fit_s"] = elapsed
        fits[arm] = info
        results[arm], _ = log.measure(
            "recount", recount, ctx.shared, ctx.train_meta, dev.pop(arm), train.pop(arm), arm=arm
        )
        require(frozen(model, modules, probes) == start, "frozen tensor drift")
    size = sum((out / k).stat().st_size for k in ctx.files)
    require(len(set(ctx.files)) == 24 and size < plan.MAX_BYTES, "artifact count or size")
    peak = peaks(model.device)
    return {
        "decision": "stop_for_review",
        "diagnostic_only": True,
        "baseline_verified": True,
        "frozen": True,
        "substitution_verified": True,
        "replay_sha256": ctx.verified,
        "fits": fits,
        "checks": checks,
        "geometry": geometry,
        "results": results,
        "files": {k: sha(out / k) for k in ctx.files},
        "artifact_bytes": size,
        "updates": sum(t["steps"] for t in fits.values()),
        "dev_passes": ctx.dev_passes,
        "train_passes": ctx.train_passes,
        "train_questions": int(ctx.train_meta["y"].size),
        "questions": int(ctx.shared["y"].size),
        "changed": int((ctx.shared["y"] != ctx.shared["z"]).sum()),
        "calibration_questions": len(sets["calibration"]) * 8,
        "cache_bytes": {k: b.nbytes() for k, b in ctx.banks.items()},
        "head_hidden_bytes": {k: sum(q.hidden.nbytes for q in v) for k, v in ctx.questions.items()},
        "peak_allocated": peak["allocated"],
        "peak_reserved": peak["reserved"],
    }
