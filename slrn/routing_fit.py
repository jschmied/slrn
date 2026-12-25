"""Paired pilot schedules and privileged supervision for modular routing."""

import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from data.dihedral import ORDERS, alphabet, multiply
from data.e1_floor import graphs, training

from . import lanes, lanes_run
from .c3_fit import batch as word_batch
from .c3_fit import learning_rate, optimizer, update
from .e1 import Trace, objective
from .e1_eval import tensors
from .routing import HEADS, store

KS = (8, 12, 16)
SEEDS = (891101, 891102)
PILOT = 1250
LONG = 12000
BATCH = 96


def digest_batch(b):
    h = hashlib.sha256()
    for a in vars(b).values():
        h.update(a.tobytes())
    return h.digest()


def batches(seed, law, steps, size, schedule):
    if schedule in ("ordered", "permuted"):
        if steps % 2:
            raise ValueError("need even steps")
        order = np.arange(steps)
        if schedule == "permuted":
            np.random.default_rng([seed, 708]).shuffle(order)
        for i in order:
            k = KS[int(i % (steps // 2)) % 3]
            yield graphs([seed, 707, int(i)], law, k, np.full(size, 1 + int(i >= steps // 2)))
    elif schedule == "mixed":
        for i in range(steps):
            yield training(seed, law, i, 12 if steps == LONG else KS[i % 3], size, None)
    else:
        raise ValueError(schedule)


def labels(b, law, device):
    depth = int(b.lengths.max())
    path = b.route[:, :depth]
    op = b.fields[np.arange(len(path))[:, None], path.clip(min=0), 0]
    state = np.zeros(len(path), dtype=np.int64)
    groups = []
    for token in op.T:
        state = multiply(token, state, ORDERS[law])
        groups.append(state)
    group = np.stack(groups, 1)
    if not np.array_equal(group[np.arange(len(path)), b.lengths - 1], b.answer):
        raise ValueError("bad prefix labels")
    end = np.arange(1, depth + 1)[None, :] == b.lengths[:, None]
    return {
        k: torch.as_tensor(v, device=device)
        for k, v in {
            "addr": path,
            "op": op,
            "group": group,
            "branch": group % 2,
            "halt": end,
        }.items()
    }


def teacher(labels, classes, draw, p):
    return {
        "force": (draw < p) & (labels["addr"] >= 0),
        "op": F.one_hot(labels["op"], classes).float(),
        "branch": labels["branch"].float(),
    }


def local_loss(tr, y, heads):
    d = y["addr"].shape[1]
    valid = (tr.address[:, :d] == y["addr"]).int().cumprod(1).bool() & (y["addr"] >= 0)
    # Dense unmasked prefixes so bad STOP alone cannot erase the branch gradient.
    masks = {"op": valid, "halt": valid, "branch": valid & ~y["halt"]}
    costs = {
        "op": F.cross_entropy(tr.op_logits[:, :d].transpose(1, 2), y["op"], reduction="none"),
        "branch": F.binary_cross_entropy_with_logits(
            tr.branch_logits[:, :d], y["branch"].float(), reduction="none"
        ),
        "halt": F.binary_cross_entropy_with_logits(
            tr.raw_halt_logits[:, :d], y["halt"].float(), reduction="none"
        ),
    }
    return sum((costs[k] * masks[k]).sum() / masks[k].sum().clamp(min=1) for k in heads)


def train_step(model, b, law, regime, single, step, steps, device, seed):
    x, q = tensors(b, device)
    bank = store(x, "slot")
    target = torch.as_tensor(b.answer, device=device)
    if regime == "A":
        tr = model(bank, q)
        return objective(Trace(tr.raw_logits, tr.raw_halt_logits, None), target), 0.0
    y = labels(b, law, device)
    warm = steps // 5
    p = (
        max(0.0, min(1.0, (4 * steps // 5 - step) / max(1, 4 * steps // 5 - warm)))
        if regime == "C"
        else 0.0
    )
    forced = None
    if p > 0:
        rng = np.random.default_rng([seed, 709, step])
        draw = torch.as_tensor(rng.random(y["addr"].shape), device=device)
        forced = teacher(y, model.classes, draw, p)
    exact = tuple(k for k in HEADS if single and k != single)
    tr = model(bank, q, teacher=forced, exact=exact, analytic=bool(single))
    loss = local_loss(tr, y, [single] if single else HEADS)
    if step >= warm and not single:
        hazard = tr.raw_halt_logits
        if forced is not None:
            # Supplied CONTINUE/STOP only for teacher choices. Keep raw logits for local BCE.
            d = y["halt"].shape[1]
            supplied = torch.where(y["halt"], 50.0, -50.0)
            hazard = torch.cat(
                (torch.where(forced["force"], supplied, hazard[:, :d]), hazard[:, d:]), 1
            )
        loss = loss + objective(Trace(tr.raw_logits, hazard, None), target)
    return loss, p


def fit(model, plan, progress):
    opt = optimizer(model)
    seed = plan["seed"]
    steps = plan["steps"]
    stream = batches(seed, plan["law"], steps, plan["size"], plan["schedule"])
    model.train()
    seals = []
    for i, b in enumerate(stream):
        seals.append(digest_batch(b))
        opt.zero_grad(set_to_none=True)
        lr = learning_rate(i, steps)
        opt.param_groups[0]["lr"] = lr
        loss, p = train_step(
            model, b, plan["law"], plan["regime"], plan["single"], i, steps, plan["device"], seed
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
        )
        opt.step()
        if i % 50 == 0 or i + 1 == steps:
            progress(
                {"step": i + 1, "loss": loss.item(), "grad": norm.item(), "lr": lr, "teacher": p}
            )
    return {
        "order": hashlib.sha256(b"".join(seals)).hexdigest(),
        "multiset": hashlib.sha256(b"".join(sorted(seals))).hexdigest(),
    }


def word_control(model, law, seed, device, order, smoke):
    """Separate #124 endpoint task. Permute batches without changing their contents."""
    cfg = lanes_run.protocol("smoke" if smoke else "screen", law, None if smoke else 1)
    cfg.update(seed=seed, lengths=[], device=device)
    book, train, _, _ = lanes_run.streams(cfg)
    if not smoke and len(train) != 1250:
        raise ValueError("wrong #124 schedule")
    idx = np.arange(len(train))
    if order == "permuted":
        np.random.default_rng([seed, 710]).shuffle(idx)
    net = lanes.build("SO4x3", cfg).to(device)
    opt = optimizer(net)
    seals = []
    for i, j in enumerate(idx):
        b = train[j]
        seals.append(hashlib.sha256(b["x"].tobytes() + b["group"].tobytes()).digest())
        opt.param_groups[0]["lr"] = learning_rate(i, len(train))
        update(net, opt, *word_batch(b, "group", device))
    letters = alphabet(ORDERS[law])[0]
    scores = {}
    with torch.no_grad():
        # An independent endpoint test including longer words, never graph traversal.
        rng = np.random.default_rng([seed, 711])
        for length in (3, 8, 32, 64):
            tokens = rng.integers(6, size=(192, length))
            answer = np.zeros(len(tokens), dtype=int)
            for op in letters[tokens].T:
                answer = multiply(op, answer, ORDERS[law])
            z = net(torch.as_tensor(book["tokens"][tokens], device=device))
            top = z.topk(2).values
            ok = (z.argmax(-1) == torch.as_tensor(book["group"][answer], device=device)) & (
                top[:, 0] > top[:, 1]
            )
            scores[length] = int(ok.sum())
        for op, slot in zip(letters, book["tokens"], strict=True):
            model.raw[op].copy_(net.raw[slot])
        model.decoder.weight.copy_(net.head.weight[book["group"].tolist()])
    return {
        "order": hashlib.sha256(b"".join(seals)).hexdigest(),
        "multiset": hashlib.sha256(b"".join(sorted(seals))).hexdigest(),
        "endpoint_hits_of_192": scores,
        "steps": len(train),
        "letters": letters.tolist(),
    }
