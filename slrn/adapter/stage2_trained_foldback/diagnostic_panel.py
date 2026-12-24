"""Fixed-record tfb1 copy crossover and descriptive contrasts. No model or fitting."""

import json
from collections import Counter

import numpy as np

from ..bench import require
from ..stage0 import sha
from ..stage2_joint_readout.seals import verify
from ..stage2_slot_patch.experiment import read
from .metrics import check_h2_scores, check_single_task_scores
from .protocol import CATEGORIES, H2_LEN, H2_SLOT, PLACEHOLDER_OPTIONS

REPORT = "034287c5593bc09aac4affa6750a47c57785cbe72b71d2769fea5b6f4c04c9c8"
BRIDGE = "296030f5115d4ac74ffd9a167300661c8dfcea5115173e81a4b12598b0993ad8"
FOLD = "arm-TRAINED-FOLD-28"
RECORDS = (100, 280)
OPTIONS = (48, 50, 52, 54)
MATERIAL = 5.0
GAP = 100 * (93 / 160 - 185 / 480)


def sealed(folder):
    """The history pin authenticates the complete file list, including the original score arrays."""
    require(sha(folder / "report.json") == REPORT, "tfb1 report drift")
    report = json.loads((folder / "report.json").read_text())
    verify(
        folder,
        {
            **report["files"],
            "plan.json": report["plan_sha256"],
            "completed.json": report["completed_sha256"],
        },
    )
    require(
        report["files"]["adapter.safetensors"] == BRIDGE
        and report["validation"]["selected_epoch"] == 13,
        "wrong bridge",
    )
    panel = json.loads((folder / "manifest.json").read_text())
    val, _ = read(folder, "val_copy")
    ev, _ = read(folder, FOLD)
    check_single_task_scores(panel["val_contexts"], val, panel["candidates"]["val_copy"])
    check_h2_scores(panel, ev)
    require(
        int((val["top"] == val["gold"]).sum()) == 93
        and int((ev["top"][::2] == ev["gold"][::2]).sum()) == 185,
        "original counts",
    )
    return panel


def receivers(panel):
    """Nine neutral receivers per record. Real orders are the original record 100 quartet."""
    rows = panel["h2_rows"]
    placeholder = panel["val_h2_neutral"]["280"]
    anchors = rows[:16:4]
    first = anchors[0]["options"]
    require(len(first) == 4 and set(first) == set(CATEGORIES), "category list")
    tokens = panel["tokens"]
    require(
        [placeholder[j] for j in OPTIONS] == [tokens[w] for w in PLACEHOLDER_OPTIONS],
        "placeholder list",
    )
    result = {}
    for number in RECORDS:
        neutral = list(placeholder)
        if number == 100:
            neutral[38:41] = anchors[0]["neutral"][38:41]
        require(len(neutral) == H2_LEN and neutral[H2_SLOT] == 9788, "neutral layout")
        group = {"P": neutral}
        for i, row in enumerate(anchors):
            order = first[i:] + first[:i]
            require(
                row["h2_number"] == 100 and row["rotation"] == i and row["options"] == order,
                "real rotation drift",
            )
            real = list(neutral)
            for j, word in zip(OPTIONS, order, strict=True):
                real[j] = tokens[word]
            cat = list(real)
            cat[58] = rows[1]["neutral"][58]
            require(cat != real and all(real[j] != neutral[j] for j in OPTIONS), "task or options")
            if number == 100:
                require(
                    real == row["neutral"] and cat == rows[4 * i + 1]["neutral"], "anchor layout"
                )
            group[f"R{i}"] = real
            group[f"C{i}"] = cat
        result[str(number)] = group
    return result


def cohorts(panel):
    val, ev = panel["val_contexts"], panel["h1_rows"]
    for rows, key, words, repeats in ((val, "ctx_idx", 80, 2), (ev, "h1_id", 120, 1)):
        counts = Counter(r["word"] for r in rows)
        require(
            len(counts) == words
            and set(counts.values()) == {repeats}
            and all(r[key] == i for i, r in enumerate(rows)),
            "carrier alignment",
        )
    require(len({r["word"] for r in val + ev}) == 200, "word overlap")
    require(
        Counter(r["pair_idx"] for r in ev) == Counter({i: 2 for i in range(60)}),
        "eval pair alignment",
    )
    return {"V": val, "E": ev}


def arms(panel):
    for record, group in receivers(panel).items():
        for cohort, rows in cohorts(panel).items():
            for kind, ids in group.items():
                category = kind.startswith("C")
                if category and cohort == "V":
                    continue
                choices = "category" if category else ("val_copy" if cohort == "V" else "copy")
                targets = (
                    [{"gold": panel["tokens"][r["label"]]} for r in rows] if category else rows
                )
                yield f"{record}-{cohort}{kind}", cohort, ids, targets, panel["candidates"][choices]


def layout(panel):
    return {
        name: {
            "ids": ids,
            "gold": [r["gold"] for r in rows],
            "candidates": candidates,
            "carriers": cohort,
        }
        for name, cohort, ids, rows, candidates in arms(panel)
    }


def decompose(vp, vr, ep, er):
    """Arguments and differences are in percentage points."""
    v, e = round(vp - vr, 12), round(ep - er, 12)
    p, w = (v + e) / 2, ((vp - ep) + (vr - er)) / 2
    return {
        "V_loss": v,
        "E_loss": e,
        "placeholder_gap": vp - ep,
        "real_gap": vr - er,
        "P": round(p, 10),
        "W": round(w, 10),
        "interaction": round(v - e, 10),
        "fixed_gap": vp - er,
        "original_minus_fixed": GAP - (vp - er),
    }


def guide(contrasts):
    signals = []
    for c in contrasts:
        if abs(c["interaction"]) >= MATERIAL or c["V_loss"] * c["E_loss"] < 0:
            return "cohort_specific"
        signals.append((c["P"] >= MATERIAL, c["W"] >= MATERIAL))
    if len(set(signals)) != 1:
        return "record_sensitive"
    return {
        (False, False): "unresolved",
        (True, False): "vary_real_lists",
        (False, True): "word_generalization",
        (True, True): "both",
    }[signals[0]]


def summarize(panel, scores):
    """All words have equal multiplicity. Average orders and contexts before comparing cohorts."""
    groups = cohorts(panel)

    def record(number):
        cells, flips, orders = {}, {}, {}

        def stats(hit, ce):
            return {
                "hits": int(hit.sum()),
                "rows": int(hit.size),
                "accuracy_pct": 100 * float(hit.mean()),
                "gold_ce": float(ce.mean()),
            }

        def cell(key, kinds):
            parts = [scores[f"{number}-{key[0]}{kind}"] for kind in kinds]
            hit = np.stack([a["top"] == a["gold"] for a in parts])
            ce = np.stack([a["nll"] for a in parts]).astype(np.float64)
            cells[key] = stats(hit, ce)
            if len(parts) > 1:
                orders[key] = [stats(h, z) for h, z in zip(hit, ce, strict=True)]
            return hit

        for split in ("V", "E"):
            base = cell(split + "P", ["P"])
            real = cell(split + "R", [f"R{i}" for i in range(4)])
            flips[split] = {
                "losses": int((base & ~real).sum()),
                "gains": int((~base & real).sum()),
                "comparisons": int(real.size),
            }
            if split == "E":
                eval_copy = real
        category = cell("EC", [f"C{i}" for i in range(4)])
        pair_hits = np.ones((4, 60), dtype=bool)
        by_position = np.zeros(4, dtype=int)
        for j, row in enumerate(groups["E"]):
            pair_hits[:, row["pair_idx"]] &= eval_copy[:, j] & category[:, j]
            for i, order in enumerate(panel["h2_rows"][:16:4]):
                by_position[order["options"].index(row["label"])] += int(category[i, j])
        return {
            "cells": cells,
            "by_order": orders,
            "flips": flips,
            "category_hits_by_position_of_120": by_position.tolist(),
            "all_four": {"hits": int(pair_hits.sum()), "quartets": int(pair_hits.size)},
            "contrast_pp": decompose(*(cells[k]["accuracy_pct"] for k in ("VP", "VR", "EP", "ER"))),
        }

    records = {str(n): record(n) for n in RECORDS}
    return {
        "records": records,
        "branch": "P1" if records["100"]["contrast_pp"]["P"] >= MATERIAL else "P0",
        "original_gap_pp": GAP,
        "guide": guide([r["contrast_pp"] for r in records.values()]),
        "words": {"V": 80, "E": 120},
        "material_pp": MATERIAL,
        "tfb1_verdict": "FAIL",
        "scope": "Descriptive only. W includes checkpoint selection, H1 context and word mix.",
    }
