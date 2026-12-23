"""Keep reference prompts independent. Splice exactly one slot into a fresh clone."""

import hashlib

import numpy as np
import torch

from ..bench import require
from ..s1_model import blocks
from ..stage2_task_search.experiment import scores

DEPTHS = (0, 14, 26)


def raw(x):
    return x.contiguous().view(torch.uint8)


def sha_tensor(x):
    return hashlib.sha256(raw(x).cpu().numpy()).hexdigest()


def same(x, y):
    return x.dtype == y.dtype and x.shape == y.shape and torch.equal(raw(x), raw(y))


def project(model, h):
    require(torch.isfinite(h).all(), "nonfinite final residual")
    logits = model.lm_head(model.model.norm(h)[:, -1]).float()
    require(torch.isfinite(logits).all(), "nonfinite logits")
    return logits


def neutral_equal(x):
    return same(x[0::4], x[2::4]) and same(x[1::4], x[3::4])


def check_prefix(t, n, s):
    for x in (t, n):
        require(x.dtype == torch.bfloat16 and torch.isfinite(x).all(), "invalid residual")
        require(same(x[::2, : s + 1], x[1::2, : s + 1]), "instruction affected donor")
    require(same(t[:, :s], n[:, :s]) and neutral_equal(n), "prefix or receiver changed")
    return {
        "instruction_equal": True,
        "before_slot_equal": True,
        "neutral_equal": True,
        "before_slot": sha_tensor(t[:, :s]),
        "T_prefix": sha_tensor(t[:, : s + 1]),
        "N_prefix": sha_tensor(n[:, : s + 1]),
    }


def select(panel, start):
    rows = panel["true"][start : start + 64]
    receivers = [panel["neutral"][r["neutral"]] for r in rows]
    require(
        len(rows) == 64 and [r["donor"] for r in rows] == [start + i - i % 2 for i in range(64)],
        "batch order",
    )
    return {"T": rows, "N": receivers}


def record(panel, start, logits):
    gold = [x["gold"] for x in panel["true"][start : start + 64]]
    return dict(gold=np.asarray(gold), **scores(logits, [panel["letters"]] * 64, gold))


@torch.no_grad()
def text_batch(model, panel, start):
    base = model.model
    pos = torch.tensor([panel["positions"]], device=model.device).expand(64, -1)
    s = panel["slot"]
    data, trace, cache = {}, {}, {}
    for arm, rows in select(panel, start).items():
        ids = torch.tensor([x["ids"] for x in rows], device=model.device)
        h = base.embed_tokens(ids)
        prev = 0
        for d in DEPTHS:
            if d:
                h = blocks(base, base.layers[prev:d], h, pos)
            cache[arm, d] = h
            data[f"{arm}{d}"] = h[:, s].contiguous().view(torch.int16).cpu().numpy()
            prev = d
        h = blocks(base, base.layers[prev:], h, pos)
        logits = project(model, h)
        if arm == "N":
            require(neutral_equal(logits), "neutral logits changed")
        cache[arm] = logits
        trace[arm] = {"input": sha_tensor(ids), "logits": sha_tensor(logits)}
        data.update({arm + "/" + k: v for k, v in record(panel, start, logits).items()})
    trace["positions"] = sha_tensor(pos)
    trace["prefix"] = {str(d): check_prefix(cache["T", d], cache["N", d], s) for d in DEPTHS}
    return data, trace, cache


def replace(receiver, values, s):
    require(
        values.shape == receiver[:, s].shape and receiver.dtype == values.dtype == torch.bfloat16,
        "invalid patch",
    )
    h = receiver.clone()
    h[:, s] = values
    require(
        same(h[:, s], values)
        and same(h[:, :s], receiver[:, :s])
        and same(h[:, s + 1 :], receiver[:, s + 1 :]),
        "patch escaped slot",
    )

    def off(x):
        return sha_tensor(torch.cat((x[:, :s], x[:, s + 1 :]), dim=1))

    return h, {
        "before": sha_tensor(receiver),
        "after": sha_tensor(h),
        "slot": sha_tensor(h[:, s]),
        "off_before": off(receiver),
        "off_after": off(h),
    }


@torch.no_grad()
def patch_batch(model, panel, start, cache):
    s = panel["slot"]
    base = model.model
    pos = torch.tensor([panel["positions"]], device=model.device).expand(64, -1)
    donors = [r["donor"] - start for r in select(panel, start)["T"]]
    data = {"donors": np.array(donors) + start}
    trace = {}
    for d in DEPTHS:
        # Positive replay at the embedding, then identity and cross interventions.
        for receiver, source in [("N", "T")] if d == 0 else [("N", "N"), ("T", "T"), ("N", "T")]:
            name = ("P" if source != receiver else source) + str(d)
            values = cache[source, d][donors, s]
            h, info = replace(cache[receiver, d], values, s)
            y = project(model, blocks(base, base.layers[d:], h, pos))
            if d == 0 or source == receiver:
                require(same(y, cache[source]), "full-logit replay failed " + name)
                info["replay"] = source
            else:
                data.update({name + "/" + k: v for k, v in record(panel, start, y).items()})
            trace[name] = dict(**info, logits=sha_tensor(y))
    return data, trace
