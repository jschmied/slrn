"""One sequential screen. No answer choices enter the decoder."""

import hashlib
import json
import time

import numpy as np
import torch

from ..bench import require
from ..direct_panel.experiment import peaks
from ..s1_model import blocks, gather
from ..stage0 import save, sha
from ..stage2_intermediate.experiment import store
from .metrics import metadata, recount


def forward(model, rows, starts, width):
    require(0 < len(rows) <= 64 and len(rows) == len(starts), "chunk drift")
    ids = torch.tensor(
        [list(r["ids"]) + [0] * (width - len(r["ids"])) for r in rows], device=model.device
    )
    ends = torch.tensor([r["end"] for r in rows], device=model.device)
    pos = torch.as_tensor(starts, device=model.device)[:, None] + torch.arange(
        width, device=model.device
    )
    base = model.model
    hidden = blocks(base, base.layers, base.embed_tokens(ids), pos)
    return model.lm_head(base.norm(gather(hidden, ends)))


def scores(logits, tokens, targets):
    x = logits.float()
    require(x.ndim == 2 and len(x) == len(tokens) and torch.isfinite(x).all(), "invalid logits")
    choices = torch.as_tensor(tokens, dtype=torch.long, device=x.device)
    gold = torch.as_tensor(targets, dtype=torch.long, device=x.device)
    correct = x.gather(1, gold[:, None]).flatten()
    z = x.gather(1, choices)
    ties = z == z.amax(1, keepdim=True)
    top_logit, top = x.max(1)
    lse = x.logsumexp(1)
    other, idx = x.scatter(1, gold[:, None], -torch.inf).max(1)
    fields = {
        "top": top,
        "top_logit": top_logit,
        "other": other,
        "other_id": idx,
        "ties": (x == top_logit[:, None]).sum(1),
        "candidate": z,
        "lse": lse,
        "nll": lse - correct,
        "forced": choices.masked_fill(~ties, torch.iinfo(torch.long).max).amin(1),
        "forced_ties": ties.sum(1),
        "margin": correct - other,
        "forced_margin": correct - z.masked_fill(choices == gold[:, None], -torch.inf).amax(1),
    }
    return {k: v.cpu().numpy() for k, v in fields.items()}


def combine(parts):
    require(all(p.keys() == parts[0].keys() for p in parts), "missing field")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


@torch.no_grad()
def evaluate(model, group, width):
    meta = metadata(group)
    rows = [r for c in group for r in c["rows"]]
    require(len(group) == 8 and len(rows) in (64, 144), "invalid batch")
    parts = []
    check = hashlib.sha256()
    for j in range(0, len(rows), 64):
        block = slice(j, j + 64)
        logits = forward(model, rows[block], meta["start"][block], width)
        check.update(logits.contiguous().view(torch.uint8).cpu().numpy())
        parts.append(scores(logits, meta["choices"][block], meta["gold"][block]))
    return {**meta, **combine(parts)}, check.hexdigest()


def budget(times, remaining):
    projected = 1.25 * ((12 - len(times)) * max(times[0], sum(times) / len(times)) + 30)
    return {
        "remaining_s": remaining,
        "with_margin_s": projected,
        "admitted": remaining >= projected,
    }


def verify(out, files):
    require(
        all(sha(out / name) == pin for name, pin in files.items())
        and {x.name for x in out.glob("*.npz")} == {k for k in files if k.endswith(".npz")},
        "evidence drift",
    )


def collect(out, p):
    parts = []
    for j in range(12):
        with np.load(out / f"panel-{p}-{j}.npz", allow_pickle=False) as archive:
            parts.append(dict(archive))
    return combine(parts)


def screen(model, panel, out, log, deadline, files):
    p = panel["panel"]
    times = []
    checks = []
    digests = []
    for j in range(12):
        group = panel["cases"][8 * j : 8 * j + 8]

        def batch(group=group, j=j):
            data, pin = evaluate(model, group, panel["width"])
            key = f"panel-{p}-{j}.npz"
            store(out, key, data)
            files[key] = sha(out / key)
            return data, pin

        (raw, pin), seconds = log.measure("evaluate", batch, panel=p, batch=j)
        times.append(seconds)
        digests.append(pin)
        if j == 0:
            (repeat, again), cost = log.measure(
                "preflight", evaluate, model, group, panel["width"], panel=p
            )
            require(
                pin == again and all(np.array_equal(v, repeat[k]) for k, v in raw.items()),
                "preflight drift",
            )
            key = f"preflight-{p}.json"
            save(
                out / key,
                {"original": pin, "repeat": again, "seconds": cost, "peak": peaks(model.device)},
            )
            files[key] = sha(out / key)
        state = budget(times, deadline - time.monotonic())
        log.event("budget", "check", batch=j, panel=p, **state)
        checks.append(state)
        require(state["admitted"], "panel exceeds budget")
    verify(out, files)
    result = recount(panel, collect(out, p))
    key = f"selection-{p}.json"
    seal = {
        "result": result,
        "eval_s": times,
        "budgets": checks,
        "logits_sha256": digests,
        "files": {k: v for k, v in files.items() if not k.startswith("selection-")},
    }
    save(out / key, seal)
    require(json.loads((out / key).read_text()) == seal, "seal drift")
    files[key] = sha(out / key)
    log.event("selection", "sealed", panel=p, passed=result["passed"], sha256=files[key])
    return result
