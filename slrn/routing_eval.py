"""Count every reached decision. Missing hops count against full-trajectory scores."""

import itertools
from time import perf_counter

import numpy as np
import torch

from data.dihedral import ORDERS, alphabet
from data.e1 import permutation_table
from data.e1_floor import graphs, twins

from .c3 import table as rotations
from .e1_eval import tensors
from .routing import HEADS, decision, store, unique
from .routing_fit import KS, labels

SUBSETS = tuple(itertools.chain.from_iterable(itertools.combinations(HEADS, j) for j in range(4)))


def panels(seed, law, stage, smoke):
    # Validation graphs are never used for the promotion gate.
    for k in (8,) if smoke else ((12,) if stage == "long" else KS):
        yield f"val-{k}", twins([seed, 715, k, 3], law, k, 3), True
        for novel in (False, True) if stage == "confirm" else (False,):
            name = f"{'novel' if novel else 'id'}-{k}"
            for d in range(1, (min(8, k // 2) if stage == "confirm" else 3) + 1):
                yield (
                    f"{name}-d{d}",
                    graphs([seed, 716, k, d], law, k, np.full(96, d), novel),
                    False,
                )
            for d in (2, 3):
                yield f"{name}-twin{d}", twins([seed, 717, k, d], law, k, d, novel), True


def count(mask):
    return int(mask.sum())


def both(mask):
    a, b = mask.chunk(2)
    return count(a & b)


def pointer_reference(b, law):
    # Explicit indexed interpreter, independent of latent state, queries and fitted weights.
    i = np.arange(len(b.start))
    pc = b.start.copy()
    state = np.zeros_like(pc)
    table = permutation_table(ORDERS[law])
    remaining = np.ones(len(pc), bool)
    for t in range(b.route.shape[1]):
        if not remaining.any():
            break
        idx = i[remaining]
        np.testing.assert_array_equal(pc[idx], b.route[idx, t])
        op, left, right, halt = b.fields[idx, pc[idx]].T
        state[idx] = table[op, state[idx]]
        pc[idx] = np.where(state[idx] % 2, right, left)
        remaining[idx] = halt == 0
        np.testing.assert_array_equal(halt == 1, b.lengths[idx] == t + 1)
    if remaining.any() or not np.array_equal(state, b.answer):
        raise ValueError("explicit pointer failed")
    return len(i)


def metrics(tr, b, y, paired):
    if any(not x.isfinite().all() for x in tr):
        raise ValueError("nonfinite trace")
    device = tr.address.device
    step, miss, pred, _, _ = decision(tr)
    d = y["addr"].shape[1]
    t = torch.arange(d, device=device)[None, :]
    length = torch.as_tensor(b.lengths, device=device)
    target = torch.as_tensor(b.answer, device=device)
    pos = t < length[:, None]
    seen = pos & (t < step[:, None])
    route = seen & (tr.address[:, :d] == y["addr"])
    prefix = route.int().cumprod(1).bool()
    op = unique(tr.op_logits[:, :d]) == y["op"]
    halt = (tr.raw_halt_logits[:, :d] >= 0) == y["halt"]
    choice = tr.branch_logits[:, :d]
    branch = (choice != 0) & ((choice > 0) == y["branch"])
    edge = pos & ~y["halt"]
    continued = seen & (t + 1 < step[:, None])
    ok = pred == target
    full = (route | ~pos).all(1)
    stop = (step == length) & ~miss
    joint = ok & full & stop
    row = {
        "n": len(b.start),
        "answer": count(ok),
        "route": count(full),
        "stop": count(stop),
        "branch": count(((branch & continued) | ~edge).all(1)),
        "op": count(((op & seen) | ~pos).all(1)),
        "joint": count(joint),
        "early": count(step < length),
        "late": count(step > length),
        "cap_miss": count(miss),
        "by_hop": [],
    }
    if paired:
        row.update(
            pairs=len(step) // 2, both=both(ok), pair_route=both(full), pair_joint=both(joint)
        )
    for j in range(d):
        correct = prefix[:, j]
        live = correct & edge[:, j] & continued[:, j]
        row["by_hop"].append(
            {
                "prefix_n": count(correct),
                "op": count(correct & op[:, j]),
                "halt": count(correct & halt[:, j]),
                "branch_n": count(live),
                "branch": count(live & branch[:, j]),
                "gate_n": count(correct & edge[:, j]),
                "gate": count(correct & edge[:, j] & branch[:, j]),
                "prefix_answer": count(correct & (unique(tr.raw_logits[:, j]) == y["group"][:, j])),
            }
        )
    # Conditional operation confusions, including D4 tokens missing in #124.
    c = tr.op_logits.shape[-1]
    guessed = unique(tr.op_logits[:, :d])
    bins = y["op"] * (c + 1) + guessed + 1
    row["op_confusion"] = (
        torch.bincount(bins[prefix], minlength=c * (c + 1)).reshape(c, c + 1).tolist()
    )
    return row, torch.stack((pred, step, miss, full, stop, joint), dim=1).cpu().numpy()


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def evaluate(model, plan, out):
    model.eval()
    device = plan["device"]
    law = plan["law"]
    results = {}
    for name, b, paired in panels(plan["seed"], law, plan["stage"], plan["smoke"]):
        x, q = tensors(b, device)
        y = labels(b, law, device)
        arrays = vars(b).copy()
        n = pointer_reference(b, law)
        result = {"pointer_hits": n, "stores": {}}
        letters = torch.as_tensor(alphabet(ORDERS[law])[0], device=device)
        excluded = ~torch.isin(y["op"], letters).all(1)
        for mem in ("slot", "m8b"):
            if name.startswith("val-") and mem != "slot":
                continue
            sync(device)
            start = perf_counter()
            bank = store(x, mem)
            sync(device)
            build_s = perf_counter() - start
            sub = {}
            analytic = bool(plan["single"])
            fixed = set(HEADS) - {plan["single"]} if analytic else set()
            combos = [()] if analytic or name.startswith("val-") or not paired else SUBSETS
            for extra in combos:
                tag = "+".join(extra) or "base"
                sync(device)
                start = perf_counter()
                tr = model(bank, q, exact=fixed.union(extra), analytic=analytic)
                sync(device)
                elapsed = perf_counter() - start
                sub[tag], arrays[f"{mem}_{tag}_decisions"] = metrics(tr, b, y, paired)
                if not extra:
                    arrays.update(
                        {f"{mem}_{key}": v.cpu().numpy() for key, v in tr._asdict().items()}
                    )
                    sub[tag].update(build_s=build_s, forward_s=elapsed)
                    hit = arrays[f"{mem}_{tag}_decisions"][:, 0] == b.answer
                    mask = excluded.cpu().numpy()
                    sub[tag]["outside_alphabet"] = [int(hit[mask].sum()), int(mask.sum())]
            if paired and not name.startswith("val-"):
                oracle = model(bank, q, exact=HEADS, analytic=True)
                sub["analytic"], arrays[f"{mem}_analytic_decisions"] = metrics(oracle, b, y, paired)
                if sub["analytic"]["joint"] != n:
                    raise ValueError("analytic ceiling failed")
                # Isolate table + decoder on correct tokens, bypass memory, branch and halt.
                ops = rotations(model.raw, "SO4x3")
                h = model.start.expand(n, -1)
                hits = []
                for j, token in enumerate(y["op"].T):
                    h = (ops[token] @ h.reshape(-1, 3, 4, 1)).flatten(1)
                    hits.append(unique(model.decoder(h)) == y["group"][:, j])
                arrays["gold_prefix"] = torch.stack(hits, 1).cpu().numpy()
                sub["gold_execution"] = [count(hit) for hit in hits]
            result["stores"][mem] = sub
        np.savez_compressed(out / f"{name}.npz", **arrays)
        results[name] = result
    return results
