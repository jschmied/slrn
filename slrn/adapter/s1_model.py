"""Frozen causal segments, trainable first-head copies and train-only calibration."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .bench import require
from .memory import Memory

CANDIDATES = ("ADD0", "GADD", "GDELTA", "COMMON")
DIAGNOSTICS = ("MARK", "BLIND")


@dataclass(frozen=True)
class Questions:
    hidden: torch.Tensor
    positions: torch.Tensor
    ends: torch.Tensor

    def delimiters(self):
        return gather(self.hidden, self.ends).reshape(-1, 8, self.hidden.size(-1))


@dataclass(frozen=True)
class Features:
    writes: dict[str, torch.Tensor]
    questions: Questions

    def nbytes(self):
        q = self.questions
        return sum(x.nbytes for x in (*self.writes.values(), q.hidden, q.positions, q.ends))


def gather(h, indices):
    return h[torch.arange(h.size(0), device=h.device), indices]


def tap(model):
    return len(model.model.layers) // 2


def norm(model):
    return model.model.layers[tap(model)].input_layernorm


def padded(rows, device):
    length = max(map(len, rows))
    return torch.tensor([tuple(r) + (0,) * (length - len(r)) for r in rows], device=device)


def question_inputs(cases, device):
    suffixes = [s for c in cases for s in c.row.suffixes]
    ids = padded(suffixes, device)
    starts = [len(c.row.original) + len(c.row.gap) for c in cases for _ in c.row.suffixes]
    pos = torch.tensor(starts, device=device)[:, None] + torch.arange(ids.size(1), device=device)
    ends = torch.tensor([len(s) - 1 for s in suffixes], device=device)
    return ids, pos, ends


def blocks(base, layers, h, pos, *, suffix=True):
    # Rows are independent. Right padding is strictly after every consumed position.
    # Match the stock suffix SDPA path. An implicit causal mask can select
    # a different GQA backward kernel even for identical BF16 logits.
    mask = None
    if suffix:
        from transformers.masking_utils import create_causal_mask

        mask = create_causal_mask(
            config=base.config,
            input_embeds=h,
            attention_mask=None,
            cache_position=torch.arange(h.size(1), device=h.device),
            past_key_values=None,
            position_ids=pos,
        )
    rope = base.rotary_emb(h, pos)
    for layer in layers:
        h = layer(
            h, attention_mask=mask, position_ids=pos, position_embeddings=rope, use_cache=False
        )
    return h


@torch.no_grad()
def cache(model, cases, controls=False):
    base = model.model
    device = model.device
    layers = base.layers[: tap(model)]
    ids, pos, ends = question_inputs(cases, device)
    questions = Questions(blocks(base, layers, base.embed_tokens(ids), pos), pos, ends)
    slots = torch.tensor([c.row.writes for c in cases], device=device)
    slots = torch.stack((slots, slots + 1), dim=1)
    writes = {}
    for variant in ("original", "edited", "wrong") if controls else ("original",):
        ids = padded(
            [c.wrong() if variant == "wrong" else getattr(c.row, variant) for c in cases], device
        )
        pos = torch.arange(ids.size(1), device=device)[None]
        h = blocks(base, layers, base.embed_tokens(ids), pos, suffix=False)
        writes[variant] = norm(model)(
            h[torch.arange(len(cases), device=device)[:, None, None], slots]
        )
    return Features(writes, questions)


class Adapter(Memory):
    def __init__(self, model, candidate, diagnostic=None):
        require(candidate in CANDIDATES and diagnostic in (*DIAGNOSTICS, None), "unknown arm")
        width = model.config.hidden_size
        dim = width // model.config.num_attention_heads
        super().__init__("GDELTA" if candidate == "COMMON" else candidate, width, dim)
        self.diagnostic = diagnostic
        self.scale = 1.0
        self.float().to(model.device)
        attn = model.model.layers[tap(model)].self_attn
        with torch.no_grad():
            copies = [(self.key, attn.k_proj), (self.value, attn.v_proj)]
            if self.arm != "ADD0":
                copies.append((self.query, attn.q_proj))
            for projection, source in copies:
                projection.weight.copy_(source.weight[:dim])
                if projection.bias is not None:
                    projection.bias.copy_(source.bias[:dim])
            self.output.weight.copy_(attn.o_proj.weight[:, :dim])

    def direction(self, x):
        if hasattr(self, "blind"):
            return F.normalize(self.blind, dim=0, eps=1e-6).expand(*x.shape[:-1], -1)
        projection = self.key if self.arm == "ADD0" else self.query
        return F.normalize(projection(x.float()), dim=-1, eps=1e-6)

    def state(self, features, variant="original"):
        writes = features.writes[variant][:, int(self.diagnostic == "MARK")]
        return self.scan(self.extract(writes))

    def read(self, x, state):
        return self.direction(x) @ state

    def injection(self, h, normalize, state):
        grouped = h.reshape(len(state), -1, h.size(-1))
        x = grouped if hasattr(self, "blind") else normalize(grouped)
        return (self.alpha * self.scale * self.output(self.read(x, state))).reshape_as(h)

    def forward(self, h, normalize, state):
        if state is None:
            return h
        return h + self.injection(h, normalize, state).to(h.dtype)


def logits(model, questions, adapter=None, state=None):
    """The upper stack sees only the clean suffix and its per-history matrix."""
    h = questions.hidden
    if adapter is not None:
        h = adapter(h, norm(model), state)
    base = model.model
    h = blocks(base, base.layers[tap(model) :], h, questions.positions)
    return model.lm_head(base.norm(gather(h, questions.ends))).float()


@torch.no_grad()
def calibrated(model, calibration, candidate, diagnostic=None):
    adapter = Adapter(model, candidate, diagnostic)
    delimiters = torch.cat([f.questions.delimiters() for f in calibration])
    if diagnostic == "BLIND":
        mean = adapter.direction(norm(model)(delimiters)).mean((0, 1))
        require(mean.norm().item() > 1e-6, "degenerate blind direction")
        if hasattr(adapter, "query"):
            del adapter.query
        adapter.blind = nn.Parameter(F.normalize(mean, dim=0))
    states = torch.cat([adapter.state(f) for f in calibration])
    delta = adapter.injection(delimiters, norm(model), states)
    raw = (delta.norm() / delimiters.float().norm()).item()
    require(math.isfinite(raw) and raw >= 1e-4, "unusable raw read scale")
    if candidate == "COMMON":
        _, shared = calibrated(model, calibration, "GADD", diagnostic)
        adapter.scale = shared["scale"]
    else:
        adapter.scale = 0.1 / raw
    return adapter, {
        "raw": raw,
        "scale": adapter.scale,
        "calibrated": raw * adapter.scale,
        "parameters": sum(p.numel() for p in adapter.parameters()),
    }
