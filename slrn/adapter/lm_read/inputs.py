"""Receipt chain, tokenizer and access boundaries for a three-command development run."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..addressing.inputs import SCREEN, indices
from ..addressing.polarity import ARMS
from ..bench import QUESTION, WORDS, Renderer, require
from ..interference.inputs import SELECTION, sources
from ..s1_data import CAP, counts, plan
from ..stable_address.inputs import prepare
from ..stage0 import DATA_SHA, sha
from ..stage1 import check_manifest
from .metrics import SPACES, gate

STABLE = "fa97f03760692517afa9a6f0dada527c0a71363402f07ee498e4bea6f8350dbe"
WRITERS = {
    "train": "4478237183ae1ba600d41091402ac9d686009560f2e6695f3d9f99fb2d3bd668",
    "calibration": "a1c53a36ae784f1dca1720e4fbd3761fcc6e7aa08c9818a8265dfff1f352f520",
    "dev": "ea5e20d1c680ad2727370461148cf58df5d3ca926d398a65eae33f690adc20f3",
}
LIMITS = {"preflight": 600, "screen": 1200, "word-order": 600}


def receipt(root, digest):
    path = root / "report.json"
    require(
        not (root / "interrupted.json").exists() and digest == sha(path),
        "interrupted or wrong receipt",
    )
    r = json.loads(path.read_text())
    for name, pin in {
        **r["files"],
        "plan.json": r["plan_sha256"],
        "completed.json": r["completed_sha256"],
    }.items():
        require(Path(name).name == name and sha(root / name) == pin, "receipt artifact drift")
    require(
        json.loads((root / "completed.json").read_text())
        == {k: v for k, v in r.items() if k not in ("total_s", "completed_sha256")},
        "incomplete output",
    )
    return r, json.loads((root / "plan.json").read_text())


def stable(root, files):
    r, p = receipt(root, STABLE)
    require(
        p["source"]
        == sources("addressing", "selection", "interference", "write_order", "stable_address")
        and p["selection_files"] == files
        and p["screen_sha256"] == SCREEN
        and p["selection_sha256"] == SELECTION
        and r["clean"]
        and r["frozen"]
        and r["passes"]["shared_ridge"] == [True] * 3
        and r["address_invariant"]
        and r["order_reproduced"]
        and r["writer"]["sha256"] == WRITERS["dev"],
        "stable-address provenance mismatch",
    )
    with np.load(root / "scores.npz", allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files if "/shared_ridge/" in k or "/" not in k}


def alternate(tok, cases):
    renderer = Renderer(tok)
    wrapper = QUESTION + renderer.tail
    rows = []
    for c in cases:
        suffixes = []
        for j, s in enumerate(c.history.queries):
            name, relation = c.history.keys[s]
            text = wrapper + f" For {name}, the {relation} code is"
            seq = renderer.encode(text)
            require(len(seq) == len(c.row.suffixes[j]) + 1, "alternate length drift")
            for side in ("original", "edited", "wrong"):
                word = c.targets(side)[j]
                require(
                    renderer.encode(text + " " + WORDS[word]) == seq + (renderer.values[word],),
                    "alternate answer boundary",
                )
            suffixes.append(seq)
        require(len(set(suffixes)) == 8, "ambiguous alternate cues")
        rows.append(replace(c, row=replace(c.row, suffixes=tuple(suffixes))))
    return rows


def datasets(tok, old):
    sets, m = plan(tok, DATA_SHA, CAP)
    check_manifest(m, CAP)
    for k, v in indices(sets["dev"]).items():
        require(np.array_equal(v, old[k]), "stable development index drift")
    writers = {}
    meta = {}
    for k, cases in sets.items():
        writers[k], meta[k] = prepare(tok, cases)
        if k in WRITERS:
            require(meta[k]["sha256"] == WRITERS[k], "writer plan drift")
    # Lock all writes before constructing even the alternate read queries.
    sets["alternate"] = alternate(tok, sets["dev"])
    alt = counts(sets["alternate"])
    require(
        (alt["queries"], alt["padded_queries"]) == (102694, 107392)
        and alt["sha256"] == "94a6ee0f5ef00b1e9ef3b977a2467aa7ed4c8c151e3fb1e8ce0c2826ff0f99a6",
        "word order drift",
    )
    return sets, writers, {"manifest": m, "writers": meta, "alternate": alt}


def admit(mode, root, digest, common):
    if mode == "preflight":
        require(root is None and digest is None, "unexpected predecessor")
        return None
    require(root is not None and digest is not None, "predecessor required")
    r, p = receipt(root, digest)
    previous = "preflight" if mode == "screen" else "screen"
    require(
        p["common"] == common
        and p["mode"] == r["mode"] == previous
        and r["frozen"]
        and r["controls_checked"]
        and r["stable_reproduced"]
        and set(r["arms"]) == set(ARMS),
        "predecessor mismatch",
    )
    if mode == "screen":
        require(
            r["decision"] == "stop_for_repricing"
            and r["updates"] == 0
            and all(
                x["disposable_steps"] == 2 and x["checks"]["gradient_error"] <= 1.0e-4
                for x in r["arms"].values()
            ),
            "invalid preflight",
        )
    else:
        require(
            r["decision"] == "word_order_eligible"
            and r["updates"] == 354
            and any(
                all(a[s]["gate"]["passed"] for s in ("restricted", "full"))
                for a in r["arms"].values()
            ),
            "no dual-space pass",
        )
    required = {f"{a}.jsonl" for a in ARMS}
    if mode == "word-order":
        required.update({"gates.json", "off.json"})
        required.update(
            f"{arm}{suffix}"
            for arm in ARMS
            for suffix in (
                ".safetensors",
                "-initial.json",
                "-mid.json",
                "-final.json",
                "-privileged.json",
            )
        )
    require(set(r["files"]) == required, "incomplete predecessor artifacts")
    return r


def verify_pass(root, previous, cases, values):
    """Admit transfer only after rebuilding the actual per-head dual pass from indexed rows."""
    off = json.loads((root / "off.json").read_text())
    passed = []
    for arm in ARMS:
        rows = json.loads((root / f"{arm}-final.json").read_text())
        rows["off"] = off
        prior = previous["arms"][arm]
        gates = {s: gate(cases, rows, values, s) for s in SPACES}
        require(all(gates[s] == prior[s]["gate"] for s in SPACES), "screen gate replay mismatch")
        if all(g["passed"] for g in gates.values()):
            passed.append(arm)
    require(passed and passed == previous["passes"], "ineligible word-order check")
