"""Replay all 133 parent passes before evaluating 1/256."""

from dataclasses import dataclass
from pathlib import Path

import torch

from ..addressing.polarity import ARMS
from ..bench import require
from ..direct_panel.experiment import peaks
from ..h2_assignment.capture import Panel, parent, rename
from ..h2_assignment.experiment import projections, verify_reads
from ..h2_assignment.protocol import CONTROLS, MAX_BYTES
from ..h2_interference.experiment import arrays, evaluate, verify_parent
from ..h2_interference.protocol import CONDITIONS
from ..h2_interference.reads import calibrate, geometry, intervene
from ..lm_read.experiment import frozen
from ..lm_read.model import encode
from ..site_scale.capture import at_head, read, replay
from ..stage0 import sha
from . import sensitivity
from .metrics import recount
from .protocol import NEW, OLD


@dataclass(kw_only=True)
class Replay(Panel):
    """Check all parent arrays in memory without writing a second copy."""

    source: Path

    def archive(self, name, raw):
        data = {"index": self.shared["index"], **raw}
        expected = read(self.source / (name + ".npz"))
        require(data.keys() == expected.keys(), "parent fields")
        self.verified["parent/" + name] = replay(data, expected)


def capture(ctx, arm, bridges, reads):
    saved = {}
    for c in NEW:
        name = arm + "-" + c
        b = bridges[c[1:]]
        zero = ctx.score(name, "zero", b, reads["zero"])
        ctx.verified[name + "-zero"] = replay(rename(zero, "off"), ctx.shared)
        data = {}
        for key in CONDITIONS[:-1]:
            data.update(ctx.score(name, key, b, reads[key]))
        row = ctx.score(name + "-row", "edited", b, reads["row"])
        saved[c] = ctx.archive(name, data | rename(row, "row"))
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
    interference,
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
    ctx = Replay(
        model, questions["dev"], sets["dev"], values, out, log, shared, {}, [], source=interference
    )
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
    log.event("ancestor", "verified", dev=ctx.passes)
    geo, info = geometry(bank, sets["dev"])
    ctx.archive("geometry", arrays(geo))
    baseline = {}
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

        evaluate(ctx, a, b, row, low)
        baseline[a] = low["original"]
        require(frozen(model, {"LDRM": b["LDRM"]}, {}) == matched, "parent projection drift")
    require(
        ctx.passes == 133
        and sum(map(len, ctx.verified.values())) == 1001
        and frozen(model, modules, probes) == start,
        "incomplete parent replay",
    )
    log.event("baseline", "verified", dev=ctx.passes)
    ctx = Panel(
        model, questions["dev"], sets["dev"], values, out, log, shared, ctx.verified, [], ctx.passes
    )
    target = torch.as_tensor(shared["target"], device=bank.keys.device, dtype=torch.long)
    geom, info = sensitivity.geometry(bank, geo, target)
    ctx.archive("geometry", arrays(geom))
    results = {}
    for a in ARMS:
        b, checks[a]["fine_calibration"] = sensitivity.calibrate(
            banks["calibration"],
            heads[a],
            probes[a]["v_mean"],
            h,
            bridges[a],
            checks[a]["norms"]["DD"]["scaled_norm"],
        )
        matched = frozen(model, {"TDRM": b["DRM"]}, {})
        (reads, raw, checks[a]["fine"]), _ = log.measure(
            "sensitivity",
            sensitivity.intervene,
            bank,
            rows[a],
            geo["edit_slot"],
            geom["T_coeff"],
            b,
            signals[a]["D"]["original"],
            baseline[a],
            arm=a,
        )
        ctx.archive(a + "-reads", arrays(raw))
        new = capture(ctx, a, b, reads)
        archived = {c: read(interference / (a + "-" + c + ".npz")) for c in OLD}
        results[a], _ = log.measure("recount", recount, shared, archived, new, arm=a)
        require(
            frozen(model, modules, probes) == start
            and frozen(model, {"TDRM": b["DRM"]}, {}) == matched,
            "frozen tensor drift",
        )
    size = sum((out / k).stat().st_size for k in ctx.files)
    require(
        len(set(ctx.files)) == 13
        and size < MAX_BYTES
        and ctx.passes == 187
        and sum(map(len, ctx.verified.values())) == 1055,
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
