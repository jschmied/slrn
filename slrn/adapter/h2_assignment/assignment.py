"""Reassign existing projected rows. No token encoding or slot lookup in ridge()."""

import torch

from ..bench import require
from ..interference.states import audit
from ..selection.probes import oracle
from ..write_order.states import expansion, write
from .protocol import TOL


def error(actual, reference):
    num = (actual - reference).flatten(1).norm(dim=1)
    den = reference.flatten(1).norm(dim=1).clamp_min(1e-8)
    ratio = num / den
    require((ratio <= TOL).all().item(), "joint permutation drift")
    return ratio.max().item()


def permute(rows, order):
    return rows.gather(1, order[..., None].expand(-1, -1, rows.size(-1)))


@torch.no_grad()
def ridge(keys, query, u, order, original):
    require(
        order.shape == keys.shape[:2] == u.shape[:2] and order.size(1) == 16, "assignment shape"
    )
    ids = torch.arange(16, device=order.device)
    require(((order.sort(1).values == ids) & (order != ids)).all().item(), "invalid derangement")
    moved = permute(u, order)
    joint_keys = permute(keys, order)
    state = write("ridge", keys, u)
    require(torch.equal(query @ state, original), "original read drift")
    joint_state = write("ridge", joint_keys, moved)
    joint = query @ joint_state
    rebound = query @ write("ridge", keys, moved)
    # This independent FP64 solve works along the feature axis. Only the
    # FP32 states above supply model predictions.
    coeff = expansion("ridge", keys, query)
    zero = query.new_zeros(())
    checks = {
        "joint_state": error(joint_state, state),
        "joint_read": error(joint, original),
        "joint_expansion": audit(joint, zero, coeff, u).max().item(),
        "rebound_expansion": audit(rebound, zero, coeff, moved).max().item(),
        "read_changes": int((rebound != original).any(-1).sum().item()),
    }
    return {"rebound": rebound, "joint": joint}, checks


@torch.no_grad()
def assign(bank, head, mean, cases, reads):
    order = torch.tensor([c.permutation for c in cases], device=bank.keys.device)
    u = head.value(bank.values["original"].float()) - mean
    original = reads["R"]["original"]
    r, checks = ridge(bank.keys, bank.query, u, order, original)
    # Direct controls follow the original key to its new location in the
    # joint arm. The reassignment keeps all keys at their original slots.
    slots = torch.tensor([c.history.queries for c in cases], device=bank.keys.device)
    moved = permute(u, order)
    joint = oracle(moved, order.argsort(1).gather(1, slots))
    rebound = oracle(moved, slots)
    require(
        torch.equal(joint, reads["D"]["original"])
        and torch.equal(rebound, oracle(u, order.gather(1, slots))),
        "direct row drift",
    )
    evidence = {k: v.cpu().numpy() for k, v in {"U": u, "original": original, **r}.items()}
    return {"R": r, "D": {"joint": joint, "rebound": rebound}}, checks, evidence
