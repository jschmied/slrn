"""I-029. Answer-only D4 training with three selector interventions."""

import hashlib
from itertools import product

import torch

from data.e1 import WIDTH, cap

from .c3 import table
from .c3_fit import learning_rate, optimizer
from .e1 import Trace, objective
from .e1_eval import tensors
from .routing import Controller, bit, hard_select, store
from .routing_fit import batches, digest_batch

SEEDS = tuple(range(891401, 891409))
FAMILIES = ("scalar", "mlp")
ARMS = ("base", "positive", "balance", "anneal", "combo")
GRID = tuple(product(SEEDS, FAMILIES, ARMS))


def initialize(seed, family, arm):
    if arm not in ARMS or family not in FAMILIES:
        raise ValueError("unregistered cell")
    torch.manual_seed(seed)
    model = Controller("D4", family)
    original = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        original.update(key.encode())
        original.update(value.numpy().tobytes())
    if arm in ("positive", "combo"):
        head = model.op_head
        with torch.no_grad():
            if family == "scalar":
                head.scale.fill_(1)
                head.bias.zero_()
            else:
                head[0].weight[:8].copy_(torch.eye(8))
                head[0].bias[:8].zero_()
                head[2].weight.zero_()
                head[2].weight[:, :8].copy_(torch.eye(8))
                head[2].bias.zero_()
    return model, original.hexdigest()


def temperature(arm, i, steps):
    if arm in ("anneal", "combo") and i < steps // 2:
        return 0.1 ** (i / (steps // 2 - 1))
    return None


def relaxed(model, bank, query, temp):
    """Training-only slot rollout. Relax the op mixture alone."""
    keys, raw, _ = bank
    h = model.start.expand(len(query), -1)
    ops = table(model.raw, "SO4x3")
    logits, stops = [], []
    for t in range(cap(keys.size(1))):
        addr = (query[:, None] @ keys.transpose(1, 2)).squeeze(1)
        payload = (hard_select(8 * addr, True)[:, None] @ raw).squeeze(1)
        left, right, info = payload.split([WIDTH, WIDTH, 9], -1)
        z = model.op_head(info[:, :8])
        if t == 0:
            first = z
        action = (z / temp).softmax(-1)
        mat = (action @ ops.flatten(1)).reshape(-1, 3, 4, 4)
        h = (mat @ h.reshape(-1, 3, 4, 1)).flatten(1)
        logits.append(model.decoder(h))
        gate = model.branch_head(h)[:, 0]
        stops.append(model.halt_head(info[:, 8:], h))
        select = bit(gate, True)[:, None]
        query = left * (1 - select) + right * select
    return Trace(torch.stack(logits, 1), torch.stack(stops, 1), None), first


def balance(first):
    q = first.softmax(-1).mean(0)
    return (q * (8 * q.clamp_min(torch.finfo(q.dtype).tiny)).log()).sum()


def step(model, b, arm, i, steps, device):
    x, q = tensors(b, device)
    bank = store(x, "slot")
    temp = temperature(arm, i, steps)
    if temp is None:
        tr = model(bank, q)
        trace = Trace(tr.raw_logits, tr.raw_halt_logits, None)
        first = tr.op_logits[:, 0]
    else:
        trace, first = relaxed(model, bank, q, temp)
    loss = objective(trace, torch.as_tensor(b.answer, device=device))
    if arm in ("balance", "combo"):
        auxiliary = balance(first)
        return loss + auxiliary, auxiliary
    return loss, None


def update(model, opt, b, arm, i, steps, device):
    seal = digest_batch(b)
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"] = learning_rate(i, steps)
    loss, aux = step(model, b, arm, i, steps, device)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
    )
    opt.step()
    return seal, loss, aux, norm


def fit(model, p, progress):
    opt = optimizer(model)
    steps, arm = p["steps"], p["arm"]
    model.train()
    seals = []
    for i, b in enumerate(batches(p["seed"], "D4", steps, p["size"], "mixed")):
        seal, loss, aux, norm = update(model, opt, b, arm, i, steps, p["device"])
        seals.append(seal)
        if i % 50 == 0 or i + 1 == steps:
            progress(
                {
                    "step": i + 1,
                    "loss": loss.item(),
                    "grad": norm.item(),
                    "lr": learning_rate(i, steps),
                    "temperature": temperature(arm, i, steps),
                    "balance": None if aux is None else aux.item(),
                }
            )
    return {
        "order": hashlib.sha256(b"".join(seals)).hexdigest(),
        "multiset": hashlib.sha256(b"".join(sorted(seals))).hexdigest(),
    }
