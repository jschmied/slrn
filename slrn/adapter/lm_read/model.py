"""Frozen writes, isolated suffixes and a single trainable delimiter projection."""

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn

from ..bench import require
from ..interference.panel import compare
from ..interference.states import audit
from ..s1_data import BATCH, batches
from ..s1_model import cache, logits, norm, tap
from ..selection.experiment import record
from ..selection.probes import swap, unit
from ..stable_address.inputs import addresses
from ..stable_address.panel import check_reset
from ..write_order.states import expansion, permutation_error, write


@dataclass(frozen=True)
class Bank:
    questions: list
    keys: torch.Tensor
    query: torch.Tensor
    values: dict

    def nbytes(self):
        return sum(t.nbytes for t in (self.keys, self.query, *self.values.values())) + sum(
            q.hidden.nbytes + q.ends.nbytes + q.positions.nbytes for q in self.questions
        )


@torch.no_grad()
def encode(model, projection, cases, writers, controls, log):
    keys = addresses(model, projection, writers)
    questions, query, values = [], [], {}
    for i, group in enumerate(batches(cases)):
        features = cache(model, group, controls)
        q = features.questions
        questions.append(q)
        query.append(
            norm(model)(q.delimiters().reshape(-1, q.hidden.size(-1))).reshape(len(group), 8, -1)
        )
        for side, v in features.writes.items():
            values.setdefault(side, []).append(v[:, 0].contiguous())
        if i % 16 == 0:
            log.event("features", "progress", batches=i + 1)
    q = unit(torch.cat(query), projection["query_mean"], projection["query"])
    require(
        len(keys) == len(q) and (q.norm(dim=-1) - 1).abs().max().item() <= 1e-5, "invalid queries"
    )
    values = {s: torch.cat(v) for s, v in values.items()}
    if controls:
        changed = torch.tensor([c.history.queries[c.row.change] for c in cases], device=q.device)
        before = torch.arange(16, device=q.device)[None, :] < changed[:, None]
        require(
            torch.equal(values["original"][before], values["edited"][before]), "noncausal writes"
        )
    return Bank(questions, keys, q, values)


@torch.no_grad()
def memory(bank, head, mean):
    """No slot indices or labels. Swap whole states before taking any donor reads."""
    reads, errors = {}, {}
    for side, v in bank.values.items():
        u = head.value(v.float()) - mean
        state = write("ridge", bank.keys, u)
        require(
            state.dtype == torch.float32 and torch.isfinite(state).all().item(), "invalid state"
        )
        errors["permutation_" + side] = permutation_error(bank.keys, u, state).max().item()
        reads[side] = bank.query @ state
        if side == "original":
            check_reset("shared_ridge", bank.keys, u, state)
            if len(bank.values) > 1:
                reads["shuffle"] = bank.query @ swap(state)
                reads["zero"] = bank.query @ torch.zeros_like(state)
                require(not reads["zero"].any(), "nonzero reset")
        if len(bank.values) > 1:
            for label in [side, "shuffle"] if side == "original" else [side]:
                donor = label == "shuffle"
                coeff = expansion("ridge", swap(bank.keys) if donor else bank.keys, bank.query)
                pred = reads[label]
                errors[label] = (
                    audit(pred, pred.new_zeros(()), coeff, swap(u) if donor else u).max().item()
                )
    return reads, errors


def replay(cases, arm, reads, probe, old):
    """Score only an audit copy using the old classifier. No return path to the model."""
    key = arm + "/shared_ridge"
    data = {
        name: np.asarray([c.targets(s) for c in cases], dtype=old[name].dtype)
        for name, s in (("y", "original"), ("z", "wrong"), ("edited", "edited"))
    }
    for side, signal in reads.items():
        record(
            data,
            key,
            "donor" if side == "shuffle" else side,
            probe["value"],
            signal + probe["v_mean"],
        )
    require(len(data) == 28, "missing replay conditions")
    return compare(data, {k: old[k] for k in data})


class Bridge(nn.Module):
    def __init__(self, model):
        super().__init__()
        width = model.config.hidden_size
        dim = width // model.config.num_attention_heads
        source = model.model.layers[tap(model)].self_attn.o_proj.weight[:, :dim]
        self.weight = nn.Parameter(source.detach().float().clone().contiguous())
        self.scale = 1.0

    def delta(self, signal):
        return self.scale * nn.functional.linear(signal, self.weight)

    def forward(self, h, normalize, payload):
        # Same signature for the cached suffix and the stock Qwen verification hook.
        signal, ends = payload
        change = self.delta(signal).reshape(len(h), -1)
        require(
            change.shape == (len(h), h.size(-1)) and ends.shape == (len(h),), "delimiter dimensions"
        )
        result = h.clone()
        idx = torch.arange(len(h), device=h.device)
        result[idx, ends] = h[idx, ends] + change.to(h.dtype)
        return result

    @torch.no_grad()
    def calibrate(self, questions, signal):
        require(self.scale == 1.0, "already calibrated")
        h = torch.cat([q.delimiters() for q in questions]).float()
        raw = (self.delta(signal).norm() / h.norm()).item()
        require(math.isfinite(raw) and raw >= 1.0e-4, "unusable calibration")
        self.scale = 0.1 / raw
        return {"raw": raw, "scale": self.scale, "parameters": self.weight.numel()}


def forward(model, q, bridge, signal):
    return logits(model, q, bridge, (signal, q.ends))


def chunks(questions, signal):
    require(len(questions) * BATCH == len(signal), "incomplete reads")
    return zip(questions, signal.split(BATCH), strict=True)


@torch.no_grad()
def geometry(bank, cases):
    t = torch.tensor([c.history.queries for c in cases], device=bank.query.device)
    coeff = expansion("ridge", bank.keys, bank.query)
    cos = bank.query.double() @ bank.keys.double().mT
    target = cos.gather(2, t[..., None]).squeeze(-1)
    effective = coeff.gather(2, t[..., None]).squeeze(-1)
    result = {
        "cosine": target.mean().item(),
        "top": (coeff.argmax(2) == t).sum().item(),
        "energy": (effective.square() / coeff.square().sum(-1)).mean().item(),
    }
    for j, k in enumerate(("name", "relation")):
        foil = torch.tensor(
            [
                [
                    next(
                        i
                        for i, f in enumerate(c.history.keys)
                        if i != s and f[j] == c.history.keys[s][j]
                    )
                    for s in c.history.queries
                ]
                for c in cases
            ],
            device=t.device,
        )
        result[k + "_margin"] = (target - cos.gather(2, foil[..., None]).squeeze(-1)).mean().item()
    return result


@torch.no_grad()
def reword(model, bank, cases, projection):
    from ..s1_model import Questions, blocks, question_inputs

    base = model.model
    questions = []
    for group in batches(cases):
        ids, pos, ends = question_inputs(group, model.device)
        h = blocks(base, base.layers[: tap(model)], base.embed_tokens(ids), pos)
        questions.append(Questions(h, pos, ends))
    hidden = torch.cat([q.delimiters() for q in questions])
    q = unit(norm(model)(hidden), projection["query_mean"], projection["query"])
    require((q.norm(dim=-1) - 1).abs().max().item() <= 1.0e-5, "invalid alternate queries")
    return replace(bank, questions=questions, query=q)
