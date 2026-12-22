"""One explicit lookup screen. A sealed pass is required before validation."""

import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from ..bench import require
from ..direct_panel.experiment import peaks
from ..s1_data import BATCH, batches
from ..stage0 import save, sha
from ..stage2_composition.experiment import budget, collect, fingerprint
from ..stage2_format.experiment import forward
from ..stage2_intermediate.experiment import store
from .inputs import ASSIGNMENTS, START
from .metrics import candidates, recount, summarize


def scores(logits, tokens):
    require(
        logits.ndim == 2 and len(logits) == 8 * len(tokens) and torch.isfinite(logits).all(),
        "logit drift",
    )
    x = logits.float()
    choices = torch.as_tensor(tokens, device=x.device, dtype=torch.long).repeat_interleave(8, 0)
    target = torch.tensor([b if s else a for s, a, b in ASSIGNMENTS], device=x.device)
    gold = choices.gather(1, target.repeat(len(tokens))[:, None]).flatten()
    u, v = x.gather(1, choices).unbind(1)
    margin = u - v
    a, b = choices.unbind(1)
    forced = torch.where(margin == 0, torch.minimum(a, b), torch.where(margin > 0, a, b))
    fields = {
        "top": x.argmax(-1),
        "forced": forced,
        "gold": gold,
        "u": u,
        "v": v,
        "margin": margin,
        "nll": F.cross_entropy(x, gold, reduction="none"),
    }
    return {k: v.reshape(-1, 8).cpu().numpy() for k, v in fields.items()}


def evaluate(model, group, width):
    require(len(group) == BATCH == 16, "batch drift")
    seq = [ids for t in group for ids in t["ids"]]
    starts = [t["start"] for t in group for _ in ASSIGNMENTS]
    # Keep whole backgrounds together. Scorer-only candidates never enter the decoder.
    logits = torch.cat(
        [forward(model, seq[j : j + 64], starts[j : j + 64], width) for j in (0, 64)]
    )
    tokens = candidates(group)
    return {
        "index": np.array([t["index"] for t in group]),
        "tokens": tokens,
        **scores(logits, tokens),
    }


@torch.no_grad()
def run(model, manifest, out, log, deadline, expected_state):
    width = manifest["width"]
    initial = fingerprint(model, {}, {})
    require(initial[1] == expected_state, "frozen parent mismatch")

    def preflight():
        first = evaluate(model, manifest["preflight"], width)
        second = evaluate(model, manifest["preflight"], width)
        require(
            all(np.isfinite(v).all() and np.array_equal(v, second[k]) for k, v in first.items()),
            "preflight repeat drift",
        )

    _, seconds = log.measure("preflight", preflight)
    cost = budget(seconds, deadline - time.monotonic())
    save(out / "preflight.json", {**cost, "peak": peaks(model.device), "width": width})
    require(cost["admitted"], "preflight cost exceeds remaining time")

    files = {k + ".json": sha(out / (k + ".json")) for k in ("manifest", "plan", "preflight")}

    def phase(name):
        for j, group in enumerate(batches(manifest[name])):
            row, _ = log.measure(name, evaluate, model, group, width, batch=j)
            key = f"{name}-{j}.npz"
            store(out, key, row)
            files[key] = sha(out / key)

    def verify_files():
        require(
            {f.name for f in out.glob("*.npz")} == {k for k in files if k.endswith(".npz")}
            and all(sha(out / k) == v for k, v in files.items()),
            "artifacts changed",
        )

    phase("screen")
    verify_files()
    first = summarize(collect(out, "screen"), START, candidates(manifest["screen"]))
    selection = {
        "screen": first,
        "files": {k: v for k, v in files.items() if k.endswith(".npz")},
        "manifest_sha256": files["manifest.json"],
        "plan_sha256": files["plan.json"],
    }
    path = out / "selection.json"
    save(path, selection)
    files[path.name] = sha(path)
    require(json.loads(path.read_text()) == selection, "selection round trip")
    log.event("selection", "sealed", passed=first["passed"], sha256=files[path.name])
    verify_files()
    if first["passed"]:
        phase("validation")
    verify_files()
    second = collect(out, "validation") if first["passed"] else None
    result = recount(collect(out, "screen"), second, manifest)
    require(
        initial == fingerprint(model, {}, {}) and first == result["screen"], "weight or score drift"
    )
    return {
        **result,
        "updates": 0,
        "teacher_calls": 0,
        "frozen": True,
        "state_sha256": initial[1],
        "peak": peaks(model.device),
        "plan_sha256": files.pop("plan.json"),
        "files": files,
    }
