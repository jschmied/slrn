"""One causal writer, value-independent addresses and isolated hard reads."""

import torch

from ..bench import require
from ..s1_model import blocks, gather, norm, padded, tap
from ..selection.probes import unit
from ..stable_address.inputs import addresses
from .inputs import PAIRS


def prefix(model, seq, starts, n):
    base = model.model
    ids = padded(seq, model.device)
    pos = starts[:, None] + torch.arange(ids.size(1), device=ids.device)
    ends = torch.tensor([len(s) - 1 for s in seq], device=ids.device)
    return blocks(base, base.layers[:n], base.embed_tokens(ids), pos), pos, ends


def write(model, head, mean, group):
    base = model.model
    marks = torch.tensor([t.marks for t in group], device=model.device)
    rows = []
    for j in range(9):
        ids = padded([t.writes[j] for t in group], model.device)
        pos = torch.arange(ids.size(1), device=model.device)[None]
        h = blocks(base, base.layers[: tap(model)], base.embed_tokens(ids), pos, suffix=False)
        v = norm(model)(h[torch.arange(len(group), device=model.device)[:, None], marks])
        rows.append((head.value(v.float()) - mean).bfloat16())
    # All rows before the first differing label must be identical.
    slots = torch.tensor([t.slots for t in group], device=model.device)
    idx = torch.arange(16, device=model.device)[None, :]
    for j in range(1, 9):
        changed = slots[:, (j - 1) // 2] if j <= 4 else slots.amin(1)
        earlier = idx < changed[:, None]
        require(torch.equal(rows[0][earlier], rows[j][earlier]), "noncausal write")
    return torch.stack(rows, 1)


def assemble(rows, slots):
    n = len(rows)
    require(
        rows.shape[1:3] == (9, 16) and slots.shape == (n, 2) and (slots[:, 0] != slots[:, 1]).all(),
        "assembly layout",
    )
    bank = rows[:, 0:1].expand(-1, 4, -1, -1).clone()
    idx = torch.arange(n, device=rows.device)
    for role in range(2):
        slot = slots[:, role]
        for j, pair in enumerate(PAIRS):
            bank[idx, j, slot] = rows[idx, 1 + 2 * role + pair[role], slot]
    return bank


def read(keys, queries, bank):
    # No target slots or code IDs. One independent query per role.
    slots = (queries.float() @ keys.float().mT).argmax(-1)
    values = bank.gather(2, slots[:, None, :, None].expand(-1, 4, -1, bank.size(-1)))
    return values.float(), slots


def separated(x):
    # x is [background, uu/uv/vu/vv, role, ...].
    return torch.equal(x[:, [0, 2], 0], x[:, [1, 3], 0]) and torch.equal(
        x[:, [0, 1], 1], x[:, [2, 3], 1]
    )


def retrieve(model, head, probes, group):
    device = model.device
    proj = probes["address"]
    keys = addresses(model, proj, [t.writer for t in group]).bfloat16()
    starts = torch.tensor([t.writer.start for t in group], device=device)
    seq = [s for t in group for s in t.queries]
    h, pos, ends = prefix(model, seq, starts.repeat_interleave(2), tap(model))
    q = unit(norm(model)(gather(h, ends)), proj["query_mean"], proj["query"]).reshape(
        len(group), 2, -1
    )
    rows = write(model, head, probes["COMMON"]["v_mean"], group)
    require(
        keys.shape == rows[:, 0].shape and all(x.isfinite().all() for x in (keys, q, rows)),
        "nonfinite memory or width mismatch",
    )
    slots = torch.tensor([t.slots for t in group], device=device)
    bank = assemble(rows, slots)
    perm = torch.tensor([t.permutation for t in group], device=device)
    donor = torch.arange(len(group), device=device) ^ 1
    both, selected = read(keys, q, bank)
    if not separated(both):
        raise ValueError(
            f"cross-read broke isolation in {[t.index for t in group]}, "
            f"selected {selected.tolist()}, intended {slots.tolist()}"
        )
    other, other_slots = read(keys[donor], q, bank[donor, 1:2].expand_as(bank))
    wrong = bank.gather(2, perm[:, None, :, None].expand_as(bank))
    reads = {
        "both": both,
        "wrong": read(keys, q, wrong)[0],
        "rotated": read(keys, q, bank.roll(1, 2))[0],
        "other": other,
        "natural": read(keys, q, rows[:, 5:])[0],
    }
    # Bind the original single-key suffix to the exact same signals.
    base = model.model
    hidden = blocks(base, base.layers[tap(model) : -2], h, pos)
    return reads, selected, other_slots, (hidden, pos, ends)
