"""Hard first-hit replay and independent CPU probes for I-029."""

import numpy as np
import torch

from data.e1 import permutation_table

from .c3 import table
from .e1_eval import tensors
from .eb import ARMS, FAMILIES, GRID, SEEDS
from .routing import Controller, store, unique
from .routing_eval import panels, pointer_reference
from .routing_fit import digest_batch
from .routing_long_grid import held_out

STORES = ("slot", "m8b")


@torch.no_grad()
def decisions(model, bank, start):
    tr = model(bank, start)
    if not torch.stack([x.isfinite().all() for x in tr]).all():
        raise ValueError("nonfinite evaluation")
    branch = torch.sign(tr.branch_logits)
    data = torch.stack(
        (
            tr.address,
            unique(tr.raw_logits),
            tr.raw_halt_logits >= 0,
            unique(tr.op_logits),
            branch,
        ),
        2,
    )
    return data.to(torch.int8).cpu().numpy()


def recount(a, b, paired):
    n, steps = b.route.shape
    if a.shape != (n, steps, 5) or a.dtype != np.int8:
        raise ValueError("bad trace")
    addr, pred, stop, op, branch = np.moveaxis(a, 2, 0)
    if not np.isin(stop, [0, 1]).all() or not np.isin(branch, [-1, 0, 1]).all():
        raise ValueError("bad binary decision")
    miss = ~stop.any(1)
    t = np.where(miss, steps - 1, stop.argmax(1))
    seen = np.arange(steps) <= t[:, None]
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
        "op_identity": int((op[row, time] == truth).sum()),
        "branch_n": len(r),
        "branch": int((branch[r, s] == np.where(right, 1, -1)).sum()),
        "logical_reads": int(seen.sum()),
        "dense_reads": n * steps,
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
        for name, b, paired in panels(plan["seed"], plan["law"], "confirm", plan["smoke"]):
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
                results[memory][name] = recount(traces[key], b, paired)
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
        for suite in ("novel", "id"):
            regular = [v for k, v in rows.items() if k.startswith(suite + "-") and "-d" in k]
            twins = {}
            for d in (2, 3):
                pairs = [
                    v
                    for k, v in rows.items()
                    if k.startswith(suite + "-") and k.endswith(f"-twin{d}")
                ]
                twins[f"d{d}"] = {
                    k: sum(r[k] for r in pairs) for k in ("both", "pair_joint", "pairs")
                }
            counts = {
                k: sum(r[k] for r in regular)
                for k in ("n", "joint", "cap_miss", "branch", "branch_n")
            }
            scores[memory][suite] = {
                **counts,
                "branch_accuracy": counts["branch"] / counts["branch_n"]
                if counts["branch_n"]
                else None,
                "twins": twins,
                "gate": held_out(rows) if suite == "novel" and not plan["smoke"] else None,
            }
    return {"inputs": inputs, "panels": results, "scores": scores}


@torch.no_grad()
def probe(model):
    """Eight one-op states, then all ordered pairs with left multiplication."""
    tokens = torch.arange(8)
    z = model.op_head(torch.eye(8))
    ids = z.argmax(-1)
    unambiguous = unique(z)
    used = set(unambiguous.tolist()) - {-1}
    ops = table(model.raw, "SO4x3")[ids]
    h = ops @ model.start.reshape(3, 4, 1)
    error = (ops[:, None] @ h[None]) - h[permutation_table(4)]
    branch = model.branch_head(h.flatten(1))[:, 0]
    decoded = model.decoder(h.flatten(1))
    if not all(x.isfinite().all() for x in (z, branch, decoded, error)):
        raise ValueError("nonfinite probe")
    return {
        "map": ids.tolist(),
        "ties": tokens[unambiguous < 0].tolist(),
        "u": len(used),
        "unused": sorted(set(range(8)) - set(ids.tolist())),
        "br": (branch >= 0).eq(tokens % 2).float().mean().item(),
        "decoder": unique(decoded).eq(tokens).float().mean().item(),
        "orbit_rms": error.square().mean().sqrt().item(),
    }


def endpoints(out, family, expected=None):
    model = Controller("D4", family).eval()
    result = {}
    for name in ("init", "final"):
        state = torch.load(out / f"{name}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        if not all(x.isfinite().all() for x in state.values()):
            raise ValueError("nonfinite checkpoint")
        if name == "init":
            if expected is not None and any(
                not torch.equal(v, state[k]) for k, v in expected.items()
            ):
                raise ValueError("wrong initialization")
            raw = state["raw"]
        result[name] = probe(model)
    result["max_abs_raw_change"] = (state["raw"] - raw).abs().flatten(1).amax(1).tolist()
    return result


def verdict(scores):
    if set(scores) != set(GRID):
        raise ValueError("incomplete grid")
    passed = {key for key, v in scores.items() if v["gate"]["pass"]}
    result = {}
    for family in FAMILIES:
        base = {s for s in SEEDS if (s, family, "base") in passed}
        for arm in ARMS:
            wins = {s for s in SEEDS if (s, family, arm) in passed}
            result[f"{family}-{arm}"] = {
                "count": len(wins),
                "pass_seeds": sorted(wins),
                "pass": len(wins) >= 6,
                "gains": sorted(wins - base),
                "losses": sorted(base - wins),
                "full_coverage_failures": [
                    s for s in SEEDS if s not in wins and scores[s, family, arm]["u"] == 8
                ],
            }
    return {"arms": result, "scalar_combo_forecast_met": result["scalar-combo"]["count"] >= 7}
