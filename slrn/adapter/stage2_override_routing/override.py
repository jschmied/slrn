"""Two alternative edits per country. All scoring is rebuilt from the stored rows."""

import numpy as np
import torch

from ..bench import require
from ..stage2_slot_patch.inference import same, sha_tensor
from .inference import donors, finish, hashes, prefix, score, splice, validate


def text_gate(q, n, t):
    stable = (q & n).all(0)
    explicit = t.all((0, 1))
    e = stable & explicit
    groups = int(e.reshape(-1, 3).any(1).sum())
    checks = {
        "stable": stable.sum() >= 24,
        "explicit": 4 * e.sum() >= 3 * stable.sum(),
        "eligible": e.sum() >= 20,
        "groups": groups >= 8,
    }
    return {
        "stable": stable.tolist(),
        "explicit": explicit.tolist(),
        "eligible": e.tolist(),
        "stable_count": int(stable.sum()),
        "eligible_count": int(e.sum()),
        "groups": groups,
        "failed": [k for k, v in checks.items() if not v],
        "reasons": [
            [k for k, v in zip(("Q", "N", "T"), flags, strict=True) if not v]
            for flags in zip(q.all(0), n.all(0), explicit, strict=True)
        ],
    }


def gated_summary(correct, cross, e):
    s = correct.all((0, 1))
    w = cross.all((0, 1))
    count = int(e.sum())
    wins = int(s[e].sum())
    diff = wins - int(w[e].sum())
    groups = []
    for j in range(12):
        mask = (np.arange(36) // 3 == j) & e
        groups.append([int(s[mask].sum()), int(mask.sum())])
    leave = [(wins - a) / (count - b) for a, b in groups]
    return {
        "interpretation": "PASS" if 10 * wins >= 7 * count and 2 * diff >= count else "MISS",
        "strict": s.tolist(),
        "cross_strict": w.tolist(),
        "eligible_rate": wins / count,
        "all_rate": float(s.mean()),
        "paired_gain": diff / count,
        "groups": groups,
        "leave_one_group_range": [min(leave), max(leave)],
    }


def recount(p, store, full):
    prior = np.array([r["prior"] for r in p["rows"]])
    goals = np.array([r["targets"] for r in p["rows"]]).T

    def load(arm, q, u=None):
        d = store.read(f"{arm}-{q}" + ("" if u is None else f"-{u}"))
        validate(d, prior if u is None or arm == "clear" else goals[u], p["choices"])
        return d

    def basic(arm):
        rows = [load(arm, q) for q in range(2)]
        return np.stack([(d["top"] == prior) & (d["ties"] == 1) for d in rows])

    def predictions(arm):
        return np.array([[load(arm, q, u)["top"] for q in range(2)] for u in range(2)])

    q, n = basic("Q"), basic("N")
    t = predictions("T") == goals[:, None]
    gate = text_gate(q, n, t)
    result = {
        "screen": "A",
        "gate": gate,
        "Q": q.mean(1).tolist(),
        "N": n.mean(1).tolist(),
        "T": t.mean(2).tolist(),
        "interpretation": "INCONCLUSIVE",
        "latent_run": full,
    }
    if not full:
        return result
    require(not gate["failed"], "patch without text pass")
    e = np.array(gate["eligible"])
    for q in range(2):
        for u in range(2):
            require(np.array_equal(load("clear", q, u)["sha"], load("N", q)["sha"]), "stale N")
        require(np.array_equal(load("final", q)["sha"], load("Q", q)["sha"]), "stale Q")
    for arm in ("wrongN", "plainN", "final"):
        result[arm] = basic(arm).mean(1).tolist()
    result["cleared"] = basic("N").mean(1).tolist()
    for arm in ("T", "direct", "matched", "wrong", "plain"):
        top = predictions(arm)
        hit = top == goals[:, None]
        retain = top == prior
        cross = top == goals[::-1, None]
        result[arm] = {
            "by_update_question": hit.mean(2).tolist(),
            "eligible": float(hit[:, :, e].mean()),
            "eligible_strict": float(hit.all((0, 1))[e].mean()),
            "strict": float(hit.all((0, 1)).mean()),
            "prior": float(retain.mean()),
            "other": float((~hit & ~retain).mean()),
            "cross": float(cross.mean()),
            "both_updates": hit.all(0).mean(1).tolist(),
            "switch": (top[0] != top[1]).mean(1).tolist(),
        }
        if arm == "direct":
            result.update(gated_summary(hit, cross, e))
        if arm == "wrong":
            result["unrelated_copy"] = {
                "true_capital": float(hit[0].mean()),
                "fictional": float(hit[1].mean()),
            }
    result["instruction_contrast"] = {
        "direct_minus_plain_strict": result["direct"]["eligible_strict"]
        - result["plain"]["eligible_strict"],
        "neutral_slot": p["rows"][0]["queries"][0]["plain_slot"],
        "instructed_slot": 46,
    }
    return result


@torch.no_grad()
def run(model, p, store):
    rows = p["rows"]
    prior = [r["prior"] for r in rows]
    targets = [[r["targets"][u] for r in rows] for u in range(2)]
    trace = []

    def inputs(q, k, u=None):
        xs = [r["queries"][q][k] for r in rows]
        return xs if u is None else [x[u] for x in xs]

    def save(arm, q, y, u=None):
        key = f"{arm}-{q}" + ("" if u is None else f"-{u}")
        gold = prior if u is None or arm == "clear" else targets[u]
        store.save(key, **score(y, gold, p["choices"]))

    store.begin("A-text")
    for q in range(2):
        for k in ("Q", "N"):
            save(k, q, finish(model, *prefix(model, inputs(q, k), 46 if k == "N" else None)))
        for u in range(2):
            save("T", q, finish(model, *prefix(model, inputs(q, "T", u), 46)), u)
    text = store.seal("text", recount(p, store, False))
    if text["gate"]["failed"]:
        return text
    store.begin("A-edits")
    v, _ = donors(model, [x for r in rows for x in r["donors"]])
    store.save("donors", vectors=v.float().cpu().numpy())
    original = sha_tensor(v)
    for q in range(2):
        for arm, key, slot in (
            ("direct", "N", 46),
            ("wrong", "wrong", 46),
            ("plain", "plain", rows[0]["queries"][q]["plain_slot"]),
        ):
            ids = inputs(q, key)
            h, pos = prefix(model, ids, slot)
            n = finish(model, h, pos)
            if arm != "direct":
                save(arm + "N", q, n)
            require(same(n, finish(model, splice(h, h[:, slot], slot, trace), pos)), "N identity")
            for u in range(2):
                h, pos = prefix(model, ids)
                y = finish(model, splice(h, v[u::2], slot, trace), pos)
                save(arm, q, y, u)
                del h, pos, y
                cleared = finish(model, *prefix(model, ids))
                require(same(n, cleared), "clear failed")
                if arm == "direct":
                    save("clear", q, cleared, u)
                    ht, pos = prefix(model, inputs(q, "T", u))
                    hn, _ = prefix(model, ids)
                    require(
                        same(ht[:, :slot], hn[:, :slot])
                        and np.array_equal(
                            hashes(finish(model, ht, pos)), store.read(f"T-{q}-{u}")["sha"]
                        ),
                        "matched source",
                    )
                    save("matched", q, finish(model, splice(hn, ht[:, slot], slot, trace), pos), u)
    for q in range(2):
        save("final", q, finish(model, *prefix(model, inputs(q, "Q"))))
    require(original == sha_tensor(v), "donor mutation")
    store.seal("splices", {"trace": trace, "donors": original, "clear": True})
    result = recount(p, store, True)
    require(result["gate"] == text["gate"], "gate drift")
    return result
