"""Only earlier cue states receive memory in the comparison."""

import torch
from torch.nn import functional as F

from ..bench import require
from ..s1_model import blocks, gather
from .inputs import GOLD, NO, YES
from .memory import prefix, retrieve

ONE = ("a_only", "b_only", "donor_a", "donor_b")
ARMS = (
    "both",
    "wrong",
    "rotated",
    "other",
    "natural",
    *ONE,
    "swapped",
    "zero",
    "bypass",
    "masked",
    "masked_bypass",
    "H",
)


def array(x):
    return x.cpu().numpy()


def score(out, key, logits):
    x = logits.float().reshape(-1, 4, logits.size(-1))
    gold = x.new_tensor(GOLD, dtype=torch.long).expand(len(x), 4)
    require(x.isfinite().all(), "nonfinite logits")
    m = x[:, :, YES] - x[:, :, NO]
    for name, value in {
        "top": x.argmax(-1),
        "yes": x[:, :, YES],
        "no": x[:, :, NO],
        "margin": m,
        "forced": torch.where(m > 0, YES, NO),
        "gold": gold,
        "nll": F.cross_entropy(x.flatten(0, 1), gold.flatten(), reduction="none").reshape_as(gold),
    }.items():
        out[key + "/" + name] = array(value)


def output(model, h, ends):
    return model.lm_head(gather(h, ends))


def single(model, bridge, states, signals):
    base = model.model
    h, pos, ends = (x.repeat_interleave(2, 0) for x in states)
    # [A(u), A(v), B(u), B(v)] for each background.
    v = torch.stack((signals[:, [0, 2], 0], signals[:, [0, 1], 1]), 1)
    injected = bridge(h, None, (v.flatten(0, 2), ends))
    require((gather(injected, ends) != gather(h, ends)).any(-1).all(), "single-key injection lost")
    final = blocks(base, base.layers[-2:], injected, pos)
    return output(model, base.norm(final), ends).float().reshape(-1, 2, 2, model.config.vocab_size)


def references(model, head, probes, readers, group):
    starts = torch.tensor([t.writer.start for t in group], device=model.device)
    seq = [s for t in group for s in t.explicit]
    h, _, ends = prefix(model, seq, starts.repeat_interleave(4), len(model.model.layers))
    out = {}
    score(out, "explicit", output(model, model.model.norm(h), ends))
    reads, selected, other, states = retrieve(model, head, probes, group)
    logits = single(model, readers["L"], states, reads["both"])
    y = torch.tensor([t.codes[:2] for t in group], device=model.device)[:, None].expand(-1, 2, -1)
    require(logits.isfinite().all(), "nonfinite single-key logits")
    out.update(
        selected=array(selected),
        other_selected=array(other),
        single_top=array(logits.argmax(-1)),
        single_gold=array(y),
        single_nll=array(
            F.cross_entropy(logits.flatten(0, 2), y.flatten(), reduction="none").reshape_as(y)
        ),
        signals=array(reads["both"]),
    )
    return out, reads


def interventions(reads):
    v = reads["both"]
    donor = v[torch.arange(len(v), device=v.device) ^ 1, 1:2].expand_as(v)
    zero = torch.zeros_like(v)

    def pair(a, b):
        return torch.stack((a[:, :, 0], b[:, :, 1]), 2)

    return dict(
        **reads,
        a_only=pair(v, zero),
        b_only=pair(zero, v),
        donor_a=pair(donor, v),
        donor_b=pair(v, donor),
        swapped=v.flip(2),
        zero=zero,
    )


def blocked(cues, length):
    # True = visible in PyTorch SDPA. Each cue can still see itself.
    col = torch.arange(length, device=cues.device)
    row = col[:, None]
    visible = (col <= row) & ~(
        (col < row) & (col[None, None, :] == cues[:, :, None]).any(1)[:, None, :]
    )
    for c in cues.T:
        edges = visible[torch.arange(len(c), device=c.device), :, c]
        require(torch.equal(edges, row.T == c[:, None]), "forbidden cue path")
    return visible[:, None]


def inject(bridge, h, cues, signals):
    idx = torch.arange(len(h), device=h.device)[:, None]
    before = h[idx, cues]
    v = signals.reshape(len(h) * 2, -1)
    changed = bridge(before.reshape(len(v), 1, -1), None, (v, cues.new_zeros(len(v)))).reshape_as(
        before
    )
    rel = (changed.float() - before.float()).norm(dim=-1) / before.float().norm(dim=-1)
    require(
        rel.isfinite().all() and torch.equal(rel > 0, v.any(-1).reshape_as(rel)),
        "injection lost or nonzero bypass",
    )
    result = h.clone()
    result[idx, cues] = changed
    return result, array(rel.reshape(-1, 4, 2))


def finish(base, h, pos, mask=None):
    if mask is None:
        h = blocks(base, base.layers[-2:], h, pos)
    else:
        rope = base.rotary_emb(h, pos)
        for layer in base.layers[-2:]:
            h = layer(
                h, attention_mask=mask, position_ids=pos, position_embeddings=rope, use_cache=False
            )
    return base.norm(h)


def invariant(key, logits):
    x = logits.reshape(-1, 4, logits.size(-1))
    if key in ("a_only", "donor_b"):
        ok = torch.equal(x[:, [0, 2]], x[:, [1, 3]])
    elif key in ("b_only", "donor_a"):
        ok = torch.equal(x[:, [0, 1]], x[:, [2, 3]])
    else:
        ok = torch.equal(x, x[:, :1].expand_as(x))
    require(ok, "answer isolation drift " + key)


def compare(model, readers, group, reads):
    base = model.model
    starts = torch.tensor([t.writer.start for t in group], device=model.device)
    h, pos, ends = prefix(model, [t.latent for t in group], starts, len(base.layers) - 2)
    cues = torch.tensor([t.cues for t in group], device=model.device)
    require(
        (cues >= 0).all() and (cues < ends[:, None]).all() and (cues[:, 0] != cues[:, 1]).all(),
        "cue outside visible prefix",
    )
    h, pos, ends, cues = (x.repeat_interleave(4, 0) for x in (h, pos, ends, cues))
    mask = blocked(cues, h.size(1))
    out = {}
    clean = finish(base, h, pos)
    bypass = output(model, clean, ends)
    invariant("bypass", bypass)
    score(out, "bypass", bypass)
    require(all(v.any(-1).all() for v in reads.values()), "missing read signal")
    for name, v in interventions(reads).items():
        changed, out[name + "/relative"] = inject(readers["L"], h, cues, v)
        logits = output(model, finish(base, changed, pos), ends)
        if name == "zero":
            require(torch.equal(logits, bypass), "zero drift")
        if name in ONE or name in ("zero", "other"):
            invariant(name, logits)
        score(out, name, logits)
        if name == "both":
            masked = output(model, finish(base, changed, pos, mask), ends)
            ref = output(model, finish(base, h, pos, mask), ends)
            require(torch.equal(masked, ref), "masked path leaked")
            invariant("masked", masked)
            score(out, "masked", masked)
            score(out, "masked_bypass", ref)
            final, out["H/relative"] = inject(readers["H"], clean, cues, v)
            control = output(model, final, ends)
            require(torch.equal(control, bypass), "H changed later logits")
            score(out, "H", control)
    return out
