"""Verify the completed screen and reconstruct only its development data."""

import json
import math
import platform
from random import Random

import numpy as np
import torch
from safetensors import safe_open

from ..bench import COUNT, Renderer, draw, prepare, require, stem
from ..s1_data import EXTENDED_CAP, SEEDS, counts, make_case
from ..s1_model import CANDIDATES, Adapter
from ..stage0 import DATA_SHA, PINS, libraries, sha, source_hashes
from ..stage1 import check_manifest

SCREEN = "9bb58d7b691d3d0c55b7bcc9111672360ac9d233a2c746602d159006138fe43f"
SIDES = ("original", "wrong")
ROUTES = ("stock", "pre", "oracle")
SPACES = ("restricted", "full")


def screen_receipt(root):
    require(not (root / "interrupted.json").exists(), "interrupted screen")
    path = root / "report.json"
    require(sha(path) == SCREEN, "wrong screen digest")
    r = json.loads(path.read_text())
    m = r["metadata"]
    require(
        r["mode"] == "screen"
        and r["decision"] == "diagnose_addressing"
        and r["frozen"]
        and set(r["arms"]) == set(CANDIDATES)
        and json.loads((root / "plan.json").read_text()) == m
        and json.loads((root / "completed.json").read_text())
        == {k: v for k, v in r.items() if k != "total_s"},
        "screen incomplete",
    )
    check_manifest(m["manifest"], EXTENDED_CAP)
    require(
        m["model"] == PINS["1.5"]
        and m["source"] == source_hashes()
        and m["libraries"] == libraries()
        and m["numpy"] == np.__version__
        and m["torch_git"] == torch.version.git_version
        and m["python"] == platform.python_version(),
        "screen source or environment drift",
    )
    return r


def development(tok, manifest):
    cells, values, digest = prepare(tok)
    renderer = Renderer(tok)
    (period,) = renderer.encode(".")
    require(
        digest == DATA_SHA == manifest["dev_sha256"] and values == manifest["values"],
        "dev tokenizer drift",
    )
    cases = [make_case(i, draw(16, i), cells[16][i], period) for i in range(COUNT)]
    Random(SEEDS["donors"]).shuffle(cases)
    require(
        counts(cases) == manifest["data"]["dev"]
        and [c.index for c in cases] == manifest["donor_order"],
        "dev order or data drift",
    )
    lengths = []
    for c in cases:
        row, h = c.row, c.history
        wrong = c.wrong()
        cues = [renderer.encode(stem(*key)) for key in h.keys]
        for j, slot in enumerate(row.writes):
            require(
                slot >= len(cues[j])
                and row.original[slot - len(cues[j]) : slot]
                == wrong[slot - len(cues[j]) : slot]
                == cues[j]
                and row.original[slot] == values[h.labels[j]]
                and wrong[slot] == values[h.labels[c.permutation[j]]],
                "write alignment",
            )
        for suffix, q in zip(row.suffixes, h.queries, strict=True):
            require(suffix[-len(cues[q]) :] == cues[q], "question alignment")
        lengths.append([len(cues[q]) for q in h.queries])
    meta = indices(cases)
    require((meta["y"] != meta["z"]).sum() == 4088, "wrong collision count")
    return cases, np.asarray(lengths)


def indices(cases):
    def foil(c, q, field):
        keys = c.history.keys
        (i,) = [i for i, k in enumerate(keys) if i != q and k[field] == keys[q][field]]
        return i

    meta = {
        "index": [c.index for c in cases],
        "target": [c.history.queries for c in cases],
        "y": [c.row.targets for c in cases],
        "z": [c.targets("wrong") for c in cases],
        "labels": [c.history.labels for c in cases],
        "permutation": [c.permutation for c in cases],
    }
    for field, name in enumerate(("name", "relation")):
        meta[name] = [[foil(c, q, field) for q in c.history.queries] for c in cases]
    return {k: np.asarray(v) for k, v in meta.items()}


def load_head(root, model, arm, receipt):
    path = root / f"{arm}.safetensors"
    pred = root / f"{arm}-predictions.json"
    require(
        sha(path) == receipt["weights_sha256"] and sha(pred) == receipt["predictions_sha256"],
        f"{arm} artifact mismatch",
    )
    head = Adapter(model, arm)
    with safe_open(path, framework="pt", device="cpu") as f:
        scale = float(f.metadata()["scale"])
        require(0 < scale < math.inf and scale == receipt["init"]["scale"], "scale mismatch")
        weights = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        require(
            all(w.dtype == torch.float32 and w.isfinite().all() for w in weights.values()),
            "invalid weights",
        )
        head.load_state_dict(weights, strict=True)
        head.scale = scale
    predictions = json.loads(pred.read_text())
    require(all(len(predictions[s]) == COUNT for s in SIDES), "prediction count")
    return head.eval().requires_grad_(False), predictions
