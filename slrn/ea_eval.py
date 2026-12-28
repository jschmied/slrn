"""Generate I-023 and fresh panels. Seal compact autonomous decisions and recount."""

from itertools import product

import numpy as np
import torch

from .e1_eval import tensors
from .ea import FAMILIES, TIERS
from .routing import store, unique
from .routing_eval import panels, pointer_reference
from .routing_fit import digest_batch
from .routing_long_grid import held_out

CASES = (("D4", 891103), ("D4", 891104), ("D4", 891105), ("D4", 891106), ("S3", 891104))
ARMS = tuple(product(FAMILIES, ("B", "A")))
GRID = tuple(product(CASES, ARMS))
CELLS = tuple(product(TIERS, GRID))
STORES = ("slot", "m8b")
SUITES = ("novel", "fresh")


def evaluation(seed, law, smoke):
    for offset in (0, 900000):
        for name, b, paired in panels(seed + offset, law, "confirm", smoke):
            if offset and not name.startswith("novel-"):
                continue
            if offset:
                name = name.replace("novel-", "fresh-")
            yield name, b, paired


@torch.no_grad()
def decisions(model, bank, start):
    tr = model(bank, start)
    if not torch.stack([x.isfinite().all() for x in tr]).all():
        raise ValueError("nonfinite evaluation")
    counts = model.act_counts
    if counts is None:
        counts = tr.address.new_zeros((*tr.address.shape, 2))
    branch = torch.sign(tr.branch_logits)
    data = torch.stack(
        (
            tr.address,
            unique(tr.raw_logits),
            tr.raw_halt_logits >= 0,
            unique(tr.op_logits),
            branch,
            counts[:, :, 0],
            counts[:, :, 1],
        ),
        2,
    )
    return data.to(torch.int8).cpu().numpy()


def recount(a, b, paired, is_ut):
    n, steps = b.route.shape
    if a.shape != (n, steps, 7) or a.dtype != np.int8:
        raise ValueError("bad trace")
    addr, pred, stop, op, branch, c0, c1 = np.moveaxis(a, 2, 0)
    if not np.isin(stop, [0, 1]).all() or not np.isin(branch, [-1, 0, 1]).all():
        raise ValueError("bad binary decision")
    miss = ~stop.any(1)
    t = np.where(miss, steps - 1, stop.argmax(1))
    seen = np.arange(steps) <= t[:, None]
    for count in (c0, c1):
        if not np.where(seen & is_ut, (count >= 1) & (count <= 4), count == 0).all():
            raise ValueError("invalid ACT depth")
    answer = pred[np.arange(n), t] == b.answer
    needed = np.arange(steps) < b.lengths[:, None]
    route = (~needed | (seen & (addr == b.route))).all(1)
    exact = (~miss) & (t + 1 == b.lengths)
    joint = answer & route & exact
    # Conditional decisions only on correct reached prefixes.
    prefix = np.logical_and.accumulate((addr == b.route) & seen & needed, axis=1)
    row, time = np.where(prefix)
    truth = b.fields[row, b.route[row, time], 0]
    edge = (time + 1 < b.lengths[row]) & (time < t[row])
    r, s = row[edge], time[edge]
    right = b.fields[r, b.route[r, s], 2] == b.route[r, s + 1]
    result = {
        "n": n,
        "answer": int(answer.sum()),
        "route": int(route.sum()),
        "stop": int(exact.sum()),
        "joint": int(joint.sum()),
        "cap_miss": int(miss.sum()),
        "early": int((t + 1 < b.lengths).sum()),
        "late": int((t + 1 > b.lengths).sum()),
        "op_n": len(row),
        "op": int((op[row, time] == truth).sum()),
        "branch_n": len(r),
        "branch": int((branch[r, s] == np.where(right, 1, -1)).sum()),
        "logical_reads": int(seen.sum()),
        "dense_reads": n * steps,
        "act_updates": int(c0.sum() + c1.sum()),
        "dense_act_updates": 8 * n * steps if is_ut else 0,
    }
    if paired:

        def both(mask):
            return int(mask.reshape(2, -1).all(0).sum())

        result.update(
            pairs=n // 2, both=both(answer), pair_route=both(route), pair_joint=both(joint)
        )
    return result


def assess(plan, path, model=None):
    """With a model write traces. Without one replay inputs and re-score sealed choices."""
    results = {k: {} for k in STORES}
    inputs = {}
    traces = {} if model is not None else np.load(path, allow_pickle=False)
    names = set()
    if model is not None:
        model.eval()
    try:
        for name, b, paired in evaluation(plan["seed"], plan["law"], plan["smoke"]):
            pointer_reference(b, plan["law"])
            inputs[name] = digest_batch(b).hex()
            if model is not None:
                x, start = tensors(b, plan["device"])
            for memory in STORES:
                if memory == "m8b" and name.startswith("val-"):
                    continue
                key = f"{name}_{memory}"
                names.add(key)
                if model is not None:
                    traces[key] = decisions(model, store(x, memory), start)
                results[memory][name] = recount(traces[key], b, paired, plan["family"] == "ut")
        if set(traces) != names:
            raise ValueError("panel coverage")
        if model is not None:
            with path.open("xb") as f:
                np.savez_compressed(f, **traces)
    finally:
        if model is None:
            traces.close()
    scores = {}
    for memory, rows in results.items():
        scores[memory] = {}
        for suite in SUITES:
            subset = {
                k.replace(suite + "-", "novel-"): v
                for k, v in rows.items()
                if k.startswith(suite + "-")
            }
            twins = {}
            for d in (2, 3):
                pairs = [v for k, v in subset.items() if k.endswith(f"-twin{d}")]
                twins[f"d{d}"] = {
                    k: sum(r[k] for r in pairs) for k in ("both", "pair_joint", "pairs")
                }
            scores[memory][suite] = {
                "twins": twins,
                "gate": None if plan["smoke"] else held_out(subset),
            }
    return {"inputs": inputs, "panels": results, "scores": scores}


def verdict(scores):
    if set(scores) != set(GRID):
        raise ValueError("incomplete grid")
    result = {}
    for arm in ARMS:
        passed = {
            suite: [
                seed
                for law, seed in CASES
                if law == "D4" and scores[((law, seed), arm)]["slot"][suite]["gate"]["pass"]
            ]
            for suite in SUITES
        }
        overlap = sorted(set(passed["novel"]) & set(passed["fresh"]))
        result["-".join(arm)] = {
            **passed,
            "same_seeds": overlap,
            "primary": len(passed["novel"]) >= 3,
            "replicated": len(overlap) >= 3,
        }
    return {
        "arms": result,
        "B_primary": [k for k, v in result.items() if k.endswith("-B") and v["primary"]],
        "B_replicated": [k for k, v in result.items() if k.endswith("-B") and v["replicated"]],
    }


def tier_verdict(scores):
    """No pooling or promotion across the independently registered budgets."""
    if set(scores) != set(CELLS):
        raise ValueError("incomplete two-tier grid")
    return {tier: verdict({key: scores[tier, key] for key in GRID}) for tier in TIERS}
