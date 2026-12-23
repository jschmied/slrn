"""One source slot per noun, independent continuations for all 35 cells."""

import numpy as np
import torch

from ..bench import require
from ..s1_model import blocks
from ..stage2_slot_patch.inference import project, replace, same, sha_tensor
from ..stage2_task_search.experiment import scores
from .inputs import SLOT

DEPTHS = (2, 6, 10, 14, 18, 22, 26)
KINDS = "MCDGU"
CELLS = tuple(k + str(d) for d in DEPTHS for k in KINDS)


def record(panel, start, logits):
    group = panel["rows"][start : start + 64]
    gold = np.array([r["gold"] for r in group])
    result = {"gold": gold}
    for j, tokens in enumerate((panel["choices"][:120], panel["choices"][120:])):
        part = scores(logits[j::2], [tokens] * 32, gold[j::2].tolist())
        result["category_logits" if j else "copy_logits"] = part.pop("candidate")
        for k, v in part.items():
            if k not in result:
                result[k] = np.empty(64, dtype=v.dtype)
            result[k][j::2] = v
    return result


def inputs(panel, start, arm):
    rows = panel["rows"]
    ids = []
    for r in rows[start : start + 64]:
        if arm in ("T", "N"):
            x = r["true" if arm == "T" else "neutral"]
        elif arm == "G":
            x = rows[r["donor"]]["true"]
        else:
            donor = panel["donors"][str(r["donor"])]
            x = donor["C"][:45] + [9788] * 22 if arm == "blank" else donor[arm]
        ids.append(x)
    pos = np.arange(len(ids[0]), dtype=np.int64)
    if arm == "G":
        pos[SLOT:] += 8
    return np.asarray(ids, dtype=np.int64), np.tile(pos, (64, 1))


def gap_blocks(base, layers, h, pos):
    # Transformers treats a non-unit position step as a packed sequence
    # boundary. Use ordinary causal indices for masking, gapped IDs for RoPE.
    from transformers.masking_utils import create_causal_mask

    t = torch.arange(h.size(1), device=h.device)
    mask = create_causal_mask(
        config=base.config,
        input_embeds=h,
        attention_mask=None,
        cache_position=t,
        past_key_values=None,
        position_ids=t.expand(len(h), -1),
    )
    rope = base.rotary_emb(h, pos)
    for layer in layers:
        h = layer(
            h, attention_mask=mask, position_ids=pos, position_embeddings=rope, use_cache=False
        )
    return h


def encode(model, panel, start, arm):
    x, p = inputs(panel, start, arm)
    ids, pos = (torch.as_tensor(v, device=model.device) for v in (x, p))
    base = model.model
    h = base.embed_tokens(ids)
    cache = {0: h}
    fn = gap_blocks if arm == "G" else blocks
    prev = 0
    for d in DEPTHS:
        h = fn(base, base.layers[prev:d], h, pos)
        cache[d] = h
        prev = d
    for v in cache.values():
        require(v.dtype == torch.bfloat16 and torch.isfinite(v).all(), "invalid hidden state")
    return cache, pos, {"ids": sha_tensor(ids), "positions": sha_tensor(pos)}


def bits(x):
    return x.contiguous().view(torch.int16).cpu().numpy()


def indices(start):
    i = np.arange(start, start + 64)
    return i - i % 16 + (i % 4) // 2 * 2, i ^ 2


@torch.no_grad()
def text_batch(model, panel, start):
    data, trace, cache = {}, {}, {}
    donors, opp = indices(start)
    first = np.arange(64) // 16 * 16
    for arm in "TN":
        states, pos, info = encode(model, panel, start, arm)
        for d, h in states.items():
            prefix = h[:, : SLOT + 1]
            ix = donors - start if arm == "T" else first
            require(same(prefix, prefix[ix]), "prefix depends on later tokens")
            require(same(h[:, :SLOT], h[first, :SLOT]), "noun changed earlier prefix")
            if arm == "N":
                require(same(h[:, :SLOT], cache["T", d][:, :SLOT]), "neutral prefix")
            cache[arm, d] = h
            data[arm + str(d)] = bits(h[:, SLOT])
            info[str(d)] = sha_tensor(h[:, :SLOT])
        base = model.model
        y = project(model, blocks(base, base.layers[26:], states[26], pos))
        if arm == "N":
            require(same(y, y[opp - start]), "neutral logits")
        data.update({arm + "/" + k: v for k, v in record(panel, start, y).items()})
        info["logits"] = sha_tensor(y)
        info["opposing_logits"] = sha_tensor(y[opp - start])
        trace[arm] = info
        cache[arm] = y
    return data, trace, cache


def source_slots(model, panel, start, cache, data, trace):
    ix = data["donors"] - start
    slots = {}
    for arm in ("C", "blank", "D", "G"):
        states, _, info = encode(model, panel, start, arm)
        s = 52 if arm == "D" else SLOT
        for d, h in states.items():
            v = h[:, s].contiguous()
            require(same(v, v[ix]), "donor reuse")
            if d == 0:
                require(same(v, cache["T", 0][ix, SLOT]), "source embedding")
            if arm == "blank":
                require(same(v, slots["C", d]), "context suffix leak")
            slots[arm, d] = v[ix]
            data[arm + str(d)] = bits(v)
        trace[arm] = info
    return slots


@torch.no_grad()
def patch_batch(model, panel, start, cache):
    donors, opp = indices(start)
    data = {"donors": donors, "opposing": opp}
    trace = {"inputs": {}, "cells": {}}
    slots = source_slots(model, panel, start, cache, data, trace["inputs"])
    base = model.model
    pos = torch.arange(67, device=model.device).expand(64, -1)
    for d in (0, *DEPTHS):
        t, n = cache["T", d], cache["N", d]
        o = t[opp - start]
        matched = t[donors - start, SLOT]
        sources = {"T": matched, "N": n[:, SLOT], "Z": o[:, SLOT], "M": matched, "U": matched}
        sources.update({k: slots[k, d] for k in "CDG"})
        before = {k: sha_tensor(v) for k, v in sources.items()}
        original = [sha_tensor(v) for v in (t, n, o)]
        for k in "MU" if d == 0 else "TNZ" + KINDS:
            name = k + str(d)
            receiver = t if k == "T" else n if k in "NU" else o
            h, m = replace(receiver, sources[k], SLOT)
            require(m["slot"] == before[k] and m["off_before"] == m["off_after"], "splice")
            if k in "TNZ":
                require(same(h, receiver), "changed identity")
            if not d:
                require(same(h, t), "embedding swap")
            # Z continues the untouched opposing state independently of the self-splice.
            if k == "Z":
                h = o.clone()
            y = project(model, blocks(base, base.layers[d:], h, pos))
            if not d or k in "TNZ":
                expected = cache["T"][opp - start] if k == "Z" else cache["N" if k == "N" else "T"]
                require(same(y, expected), "full-logit replay " + name)
            else:
                data.update({name + "/" + key: v for key, v in record(panel, start, y).items()})
            trace["cells"][name] = dict(**m, logits=sha_tensor(y))
        require(
            original == [sha_tensor(v) for v in (t, n, o)]
            and before == {k: sha_tensor(v) for k, v in sources.items()},
            "source mutation",
        )
    return data, trace
