"""RD-J1B locked comparison. Called only after both assessments have closed."""

import base64
import hashlib
import math

from . import rdj1b_fit as fit
from . import rdj1b_net as net
from . import rdj1b_program as program
from . import rdj1b_score as score
from .frozen_study import check


def external(a, b):
    # No held metric participates. A completed A receipt rules out censored 5 s fits.
    choices = []
    for name, i in a["winners"].items():
        rows = [d[name][i] for d in a["trials"].values()]
        check(all(r["total_s"] <= 5 for r in rows), "censored classical baseline")
        choices.append(
            (
                max(r["dev"] if r["dev"] is not None else math.inf for r in rows),
                sum(r["fit_s"] for r in rows),
                sum(r["bytes"] for r in rows),
                name,
                i,
            )
        )
    for name, i in b["selected"].items():
        if name.split(".")[0] not in net.ENC:
            choices.append(fit.rank(b["trials"], name, i))
    best = min(choices)
    check(math.isfinite(best[0]), "no finite external baseline")
    return best[-2:]


def evidence(stage_a, b, budget, key, name, i, relabel):
    table = "refits" if relabel else "trials"
    idx = str(i)
    if name in stage_a[budget]["winners"]:
        a = stage_a[budget]
        mode = "relabel" if relabel else "original"
        row = a["refits"][key][name] if relabel else a["trials"][key][name][i]
        result = a["scores"][key][name][mode]
        seconds = a["scores"][key][name]["acquisition_s"]
        blob = base64.b64decode(
            stage_a["programs"][f"{budget}/{key}/{name}"][int(relabel)], validate=True
        )
        check(hashlib.sha256(blob).hexdigest() == row["sha256"], "classical program")
        api = score.classic_api(blob)
    else:
        if idx not in b["refits"][key].get(name, {}):
            return None
        row = b[table][key][name][idx]
        if row["status"] != "ok":
            return None
        result = b["scores"][key][f"{name}/{i}"][table]
        seconds = (
            sum(v["total_s"] for v in b["trials"][key][name].values())
            + b["refits"][key][name][idx]["total_s"]
        )
        api = program.restore(score.checked(row))
    return {
        "name": name,
        "index": i,
        "bytes": row["bytes"],
        "state_bytes": row["state_bytes"],
        "quality": result,
        "acquisition_s": seconds,
    }, api


def metric(row, k):
    return row["quality"]["panels"][k]["p95"]


def gates(rows):
    if not {"primary", "e1", "generic", "external"} <= rows.keys():
        return {"pass_all": False, "reason": "unavailable paired program"}
    p = rows["primary"]

    def cost(r):
        return r["total_s"]["64"]

    def coverage(r):
        pairs = ((v, r["quality"]["panels"][k]) for k, v in p["quality"]["panels"].items())
        return all((a["covered"] - b["covered"]) / a["n"] >= -0.01 for a, b in pairs)

    def beats(r):
        x, y = metric(p, "fresh/64"), metric(r, "fresh/64")
        return (
            x is not None
            and y is not None
            and x < y
            and x <= 0.8 * y
            and coverage(r)
            and cost(p) <= cost(r)
            and p["state_bytes"] <= r["state_bytes"]
            and p["bytes"] <= r["bytes"]
        )

    g = rows["generic"]

    def bounded(k):
        x, y = metric(p, k), metric(g, k)
        return x is not None and y is not None and x <= y + 0.002

    flags = {
        "clean": p["quality"]["pass"],
        "representation": beats(rows["e1"]),
        "external": beats(rows["external"]),
        "compilation": all(bounded(k) for k in p["quality"]["panels"] if "/" in k),
        "runtime": 2 * cost(p) <= cost(g),
    }
    return dict(flags, pass_all=all(flags.values()))


def compare(cells, stage_a, stage_b):
    check(
        set(cells) == {f"{i}/{law}" for i in (0, 1) for law in ("rotation", "affine")},
        "paired cells",
    )
    result = {}
    for budget in ("256", "1024"):
        a, b = stage_a[budget], stage_b[budget]
        check(fit.choose(b["trials"]) == (b["selected"], b["requests"]), "selection drift")
        selected = b["selected"]
        winner = external(a, b)
        active = {**a["winners"], **selected}
        primary = selected.get(net.PRIMARY)
        failed = [
            (table, k, name, i, r["status"])
            for table in ("trials", "refits")
            for k, log in b[table].items()
            for name, grid in log.items()
            for i, r in grid.items()
            if r["status"] != "ok"
        ]
        cautions = [x for x in failed if x[-1] != "ByteBudget"]
        adequate = not cautions and set(selected) == set(fit.NAMES)
        pairs = {}
        if primary is not None:
            pairs = {
                "primary": (net.PRIMARY, primary),
                "generic": (net.GENERIC, primary),
                "e1_paired": (net.REFERENCE, primary),
                "external": winner,
            }
            if net.REFERENCE in selected:
                pairs["e1"] = (net.REFERENCE, selected[net.REFERENCE])
        cells_out = {}
        for key, c in cells.items():
            for relabel in (False, True):
                logs = {}
                apis = {}
                requested = dict.fromkeys(list(pairs.values()) + list(active.items()))
                for name, i in requested:
                    item = evidence(stage_a, b, budget, key, name, i, relabel)
                    if item is not None:
                        logs[name, i], apis[name, i] = item
                timing = score.timing(apis, c, relabel)
                costs = {}
                for ident, row in logs.items():
                    pay = score.cost(timing[ident], row["acquisition_s"])
                    row.update(pay)
                    costs[f"{ident[0]}/{ident[1]}"] = pay
                paired = {k: logs[v] for k, v in pairs.items() if v in logs}
                verdict = gates(paired)
                if len(logs) != len(requested):
                    adequate = False
                cells_out[f"{key}/{'relabel' if relabel else 'original'}"] = {
                    "gates": verdict,
                    "paired": paired,
                    "costs": costs,
                    "competent": [
                        f"{k}/{i}" for (k, i), row in logs.items() if row["quality"]["pass"]
                    ],
                }
        joint = set.intersection(*(set(log["competent"]) for log in cells_out.values()))
        result[budget] = {
            "external": winner,
            "failures": failed,
            "adequate": adequate,
            "cells": cells_out,
            "joint_passes": sorted(joint),
            "signal": adequate and all(v["gates"]["pass_all"] for v in cells_out.values()),
        }
    main = result["1024"]
    result["outcome"] = (
        "DEVELOPMENT_SIGNAL"
        if main["signal"]
        else "INCONCLUSIVE"
        if not main["adequate"]
        else "NO_ADVANTAGE"
        if main["joint_passes"]
        else "UNRESOLVED"
    )
    return result
