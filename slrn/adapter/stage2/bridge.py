"""Hold the explicit read fixed. Only the linear delimiter projection learns."""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from ..bench import require
from ..direct_panel.sites import PanelBridge, boundary, diagnostics, prefixes
from ..lm_read.model import encode
from ..p3_kv.reads import kv
from ..s1_model import blocks, gather
from ..selection.probes import swap

SITES = {"KV": "H", "A": "H", "B": "L", "C": "L"}


@dataclass
class Panel:
    questions: dict
    signals: dict
    selected: dict
    payload: int


def retrieve(keys, query, rows):
    """No slot target, label, query index or answer enters this function."""
    keys = keys.bfloat16()
    payload = {k: v.bfloat16() for k, v in rows.items()}
    original = payload["original"]
    require(keys.shape == original.shape and keys.shape[1] == 16, "payload dimensions")
    selected = {"own": (query @ keys.float().mT).argmax(-1)}
    signals = {k: kv("hard", selected["own"], v.float()) for k, v in payload.items()}
    if "wrong" in rows:
        selected["other"] = (query @ swap(keys).float().mT).argmax(-1)
        signals.update(
            other=kv("hard", selected["other"], swap(original).float()),
            shuffled=kv("hard", selected["own"], original.roll(1, 1).float()),
            zero=torch.zeros_like(signals["original"]),
        )
    require(all(torch.isfinite(t).all() for t in (keys, query, *payload.values())), "KV nonfinite")
    return signals, selected, keys[0].nbytes + original[0].nbytes


@torch.no_grad()
def panel(model, head, probes, cases, writers, controls, log):
    bank = encode(model, probes["address"], cases, writers, controls, log)
    rows = {k: head.value(x.float()) - probes["COMMON"]["v_mean"] for k, x in bank.values.items()}
    signals, slots, size = retrieve(bank.keys, bank.query, rows)
    sites = prefixes(model, bank.questions)
    return Panel({k: sites[k] for k in ("H", "L")}, signals, slots, size)


def new_bridge(model, scale):
    b = PanelBridge(model, "linear")
    b.scale = scale
    return b


@torch.no_grad()
def calibrate(model, cal, h2_scale):
    v = cal.signals["original"]

    def measure(site, scale):
        h = torch.cat([q.delimiters() for q in cal.questions[site]])
        return diagnostics(new_bridge(model, scale), h, v)

    h = measure("H", h2_scale)
    late = h["ratio"] / measure("L", 1.0)["ratio"]
    l = measure("L", late)
    require(math.isclose(l["ratio"], h["ratio"], rel_tol=1e-5), "scale drift")
    return {"H": h2_scale, "L": late}, {"H": h, "L": l}


def read(model, q, site, bridge, signal):
    h = bridge(q.hidden, None, (signal, q.ends))
    if site == "L":
        base = model.model
        h = blocks(base, base.layers[boundary(model, "L") :], h, q.positions)
        h = base.norm(gather(h, q.ends))
    else:
        require(site == "H", "unknown site")
        h = gather(h, q.ends)
    return model.lm_head(h).float(), h


def update(model, q, arm, bridge, signal, gold, opt, i, teacher=None):
    require((teacher is not None) == (arm == "C") and arm in ("A", "B", "C"), "teacher scope")
    lr = 0.0005 * (1 + math.cos(math.pi * i / 64))
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    logits, h = read(model, q, SITES[arm], bridge, signal)
    ce = F.cross_entropy(logits, gold)
    align = ce.new_zeros(())
    if teacher is not None:
        require(teacher.shape == h.shape and not teacher.requires_grad, "teacher boundary")
        align = (1 - F.cosine_similarity(h.float(), teacher.float(), dim=-1)).mean()
    (ce + align).backward()
    grad = bridge.weight.grad.norm().item()
    require(math.isfinite(grad) and grad > 0 and torch.isfinite(ce + align), "invalid update")
    opt.step()
    require(torch.isfinite(bridge.weight).all(), "invalid bridge")
    return {"step": i + 1, "lr": lr, "ce": ce.item(), "alignment": align.item(), "gradient": grad}


@torch.no_grad()
def score(model, dev, arm, bridge, side, gold):
    site = SITES[arm]
    parts = []
    for q, s, y in zip(
        dev.questions[site], dev.signals[side].split(16), gold.split(16), strict=True
    ):
        logits, _ = read(model, q, site, bridge, s)
        require(torch.isfinite(logits).all(), "invalid logits")
        parts.append((logits.argmax(1), F.cross_entropy(logits, y.flatten(), reduction="none")))
    return {
        k: torch.cat(v).reshape(-1, 8).cpu().numpy()
        for k, v in zip(("top", "ce"), zip(*parts, strict=True), strict=True)
    }
