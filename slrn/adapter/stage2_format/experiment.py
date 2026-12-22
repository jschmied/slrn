"""One reference-only training screen with a write-once selection receipt."""

import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from ..bench import require
from ..direct_panel.experiment import peaks
from ..s1_data import BATCH, batches
from ..s1_model import blocks, gather
from ..stage0 import save, sha
from ..stage2_composition.experiment import budget, fingerprint
from ..stage2_intermediate.experiment import store
from .inputs import COUNT, FORMS, LABELS
from .metrics import recount, screen


def scores(logits, labels):
    require(
        logits.ndim == 2 and len(logits) % 4 == 0 and torch.isfinite(logits).all(), "logit drift"
    )
    x = logits.float()
    a, b = labels
    gold = x.new_tensor([a, b, b, a], dtype=torch.long).repeat(len(x) // 4)
    m = x[:, a] - x[:, b]
    forced = torch.where(m == 0, min(a, b), torch.where(m > 0, a, b))
    fields = {
        "top": x.argmax(-1),
        "forced": forced,
        "gold": gold,
        "equal": x[:, a],
        "unequal": x[:, b],
        "margin": m,
        "nll": F.cross_entropy(x, gold, reduction="none"),
    }
    return {k: v.reshape(-1, 4).cpu().numpy() for k, v in fields.items()}


def forward(model, seq, starts, width):
    require(
        len(seq) == len(starts) == 4 * BATCH and all(0 < len(s) <= width for s in seq),
        "unexpected input shape",
    )
    device = model.device
    ids = torch.tensor([list(s) + [0] * (width - len(s)) for s in seq], device=device)
    pos = torch.tensor(starts, device=device)[:, None] + torch.arange(width, device=device)
    ends = torch.tensor([len(s) - 1 for s in seq], device=device)
    base = model.model
    h = blocks(base, base.layers, base.embed_tokens(ids), pos)
    return model.lm_head(base.norm(gather(h, ends)))


def evaluate(model, group, form, width):
    seq = [s for t in group for s in t["ids"][form]]
    starts = [t["start"] for t in group for _ in range(4)]
    logits = forward(model, seq, starts, width)
    return {"index": np.array([t["index"] for t in group]), **scores(logits, LABELS[form[0]])}


def load_panel(out, phase, forms):
    expected = {f"{phase}-{i}.npz" for i in range(COUNT // BATCH)} if forms else set()
    require({p.name for p in out.glob(phase + "-*.npz")} == expected, "panel files changed")
    result = {k: {} for k in forms}
    for path in sorted(expected):
        with np.load(out / path, allow_pickle=False) as archive:
            require({name.split("/")[0] for name in archive} == set(forms), "unexpected form")
            for name, array in archive.items():
                form, key = name.split("/")
                result[form].setdefault(key, []).append(array)
    return {
        k: {name: np.concatenate(parts) for name, parts in fields.items()}
        for k, fields in result.items()
    }


@torch.no_grad()
def run(model, manifest, out, log, deadline):
    width = manifest["width"]
    initial = fingerprint(model, {}, {})

    def preflight():
        repeat = None
        fixtures = manifest["preflight"]
        # The extra pass has the identical maximum padded shape as any winner.
        for form in (*FORMS, "Y4"):
            row = evaluate(model, fixtures, form, width)
            require(all(np.isfinite(v).all() for v in row.values()), "invalid preflight")
            if form == "Y4":
                if repeat is not None:
                    require(
                        all(np.array_equal(v, repeat[k]) for k, v in row.items()),
                        "preflight repeat drift",
                    )
                repeat = row

    _, seconds = log.measure("preflight", preflight)
    cost = budget(seconds, deadline - time.monotonic())
    save(out / "preflight.json", {**cost, "peak": peaks(model.device), "width": width})
    require(cost["admitted"], "preflight cost exceeds remaining time")

    def phase(name, forms):
        for j, group in enumerate(batches(manifest[name])):
            batch = {}
            for form in forms:
                row, _ = log.measure(name, evaluate, model, group, form, width, batch=j, form=form)
                batch.update({form + "/" + k: v for k, v in row.items()})
            store(out, f"{name}-{j}.npz", batch)
        return load_panel(out, name, forms)

    first = screen(phase("screen", FORMS))
    files = {p.name: sha(p) for p in sorted(out.glob("screen-*.npz"))}
    selection = {
        "screen": first,
        "files": files,
        "manifest_sha256": sha(out / "manifest.json"),
        "plan_sha256": sha(out / "plan.json"),
    }
    path = out / "selection.json"
    save(path, selection)
    seal = sha(path)
    require(json.loads(path.read_text()) == selection, "selection round trip")
    winner = first["winner"]
    log.event("selection", "sealed", winner=winner, sha256=seal)
    if winner:
        phase("validation", (winner,))
    require(
        sha(path) == seal and all(sha(out / k) == v for k, v in files.items()), "selection changed"
    )
    result = recount(
        load_panel(out, "screen", FORMS), load_panel(out, "validation", (winner,) if winner else ())
    )
    require(
        initial == fingerprint(model, {}, {}) and result["screen"] == first, "weight or score drift"
    )
    artifacts = sorted(out.glob("*.npz")) + [path, out / "manifest.json", out / "preflight.json"]
    return {
        **result,
        "updates": 0,
        "teacher_calls": 0,
        "frozen": True,
        "state_sha256": initial[1],
        "peak": peaks(model.device),
        "files": {f.name: sha(f) for f in artifacts},
    }
