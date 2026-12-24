"""Interventions on a single snapshot, followed by a CPU-only bank-level recount."""

import numpy as np
import torch
from torch.nn import functional as F

from data.track_b import canonical, edits, labels
from slrn.track_b import ARMS

LOOPS = (1, 2, 4, 8)


def tensors(data, device):
    return {k: torch.as_tensor(v, device=device) for k, v in data.items()}


@torch.no_grad()
def replay(model, test, cut, noise_seed):
    """No training state, labels, or other requests in the public query path."""
    device = model.symbol.device
    d = tensors(test, device)
    truth = tensors(labels(test), device)
    key = torch.as_tensor(canonical(test)[:, 3], device=device)
    memory = model.store(d["order"], d["values"])
    snapshot = memory.clone()
    g, h = d["second"], d["third"]

    def intact(s, disable=cut):
        return model(s, d["prompts"], d["slots"], g, cut=disable)

    out = {
        "base": intact(memory),
        "zero": intact(torch.zeros_like(memory)),
        "shuffle": intact(memory.roll(1, 0)),
        "cut": intact(memory, True),
    }
    # An idle event is the identity by construction in both M0 arms.
    idle = memory.clone()
    for _ in range(72):
        idle = idle + 0.0
    out["gap"] = intact(idle)
    h0, z1, h1 = model.first(memory, key)
    src = h0 if cut else h1
    same, q2, z2, h2 = model.second(memory, h1, src, g)
    if not torch.allclose(out["base"][:, 3], same, atol=2e-5, rtol=2e-5):
        raise ValueError("query isolation mismatch")
    out["same"] = same
    out["reuse"] = model.decode(model.step(h1, z1))
    out["unrelated"] = model.second(memory, h1, src.roll(1, 0), g)[0]
    out["first_direct"] = model.decode(h1)
    out["oracle_direct"] = model.decode(model.first(memory, truth["second_key"])[2])
    pred = out["first_direct"].argmax(-1)
    out["discrete"] = model.decode(model.first(memory, 8 * g + pred)[2])
    out["forced2"], q2_gold, _, _ = model.second(memory, h1, model.symbol[truth["y"]], g)
    correct = truth["targets"][:, 3]
    src3 = h0 if cut else h2
    out["depth3"], q3, _, _ = model.second(memory, h2, src3, h)
    out["gap3"] = model.second(idle, h2, src3, h)[0]
    out["forced3"], q3_gold, _, _ = model.second(memory, h2, model.symbol[correct], h)
    out["align1"] = F.cosine_similarity(model.address(h1, g), q2_gold, dim=-1)
    out["align2"] = F.cosine_similarity(model.address(h2, h), q3_gold, dim=-1)
    out["used_align1"] = F.cosine_similarity(q2, q2_gold, dim=-1)
    out["used_align2"] = F.cosine_similarity(q3, q3_gold, dim=-1)
    # First-address isolation checks the readout in the absence of 23 competitors.
    single = model.store(key[:, None], truth["y"][:, None])
    out["isolated"] = model.decode(model.first(single, key)[2])

    for name, twin in edits(test).items():
        m = model.store(d["order"], torch.as_tensor(twin["values"], device=device))
        _, _, other = model.first(m, key)
        other_src = h0 if cut else other
        out[name] = model.second(m, other, other_src, g)[0]
        if name == "first":
            out["swap"] = model.second(memory, h1, other_src, g)[0]
            out["reverse"] = model.second(m, other, src, g)[0]

    rng = np.random.Generator(np.random.PCG64(noise_seed))
    noise = torch.as_tensor(rng.standard_normal(tuple(h2.shape)), device=device, dtype=h2.dtype)
    noisy = h2 + 0.01 * h2.norm(dim=-1, keepdim=True) * F.normalize(noise, dim=-1)
    clean = h2
    for i in range(1, 9):
        if i in LOOPS:
            out[f"state{i}"] = clean
            out[f"noise_state{i}"] = noisy
            out[f"loop{i}"] = model.decode(clean)
            out[f"noise{i}"] = model.decode(noisy)
        if i < 8:
            clean = model.step(clean, z2)
            noisy = model.step(noisy, z2)
    if not torch.equal(memory, snapshot) or not torch.equal(memory, idle):
        raise ValueError("snapshot drift")
    out["snapshot"] = memory
    return {k: v.cpu().numpy() for k, v in out.items()}


def hit(logits, gold):
    # Ties are misses, including on both members of a switch.
    best = logits.max(-1)
    return (logits.argmax(-1) == gold) & ((logits == best[..., None]).sum(-1) == 1)


def score(logits, gold):
    if logits.shape != gold.shape + (8,):
        raise ValueError("score dimensions")
    if gold.size == 0:
        return {"n": 0, "hits": 0, "accuracy": None, "nll": None}
    a = logits.astype(np.float64)
    loss = np.logaddexp.reduce(a, axis=-1) - np.take_along_axis(a, gold[..., None], -1)[..., 0]
    k = int(hit(logits, gold).sum())
    return {"n": int(gold.size), "hits": k, "accuracy": k / gold.size, "nll": float(loss.mean())}


def ratio(success, mask):
    n = int(mask.sum())
    k = int((success & mask).sum())
    return {"n": n, "hits": k, "rate": k / n if n else None}


def summarize(data, raw, cut):
    truth = labels(data)
    targets = truth["targets"]
    gold = targets[:, 3]
    changed_targets = {k: labels(v)["targets"][:, 3] for k, v in edits(data).items()}
    new = changed_targets["first"]
    changed = new != gold
    if not np.any(changed) or not np.array_equal(changed_targets["unused"], gold):
        raise ValueError("bad intervention support")
    if not all(np.isfinite(v).all() for v in raw.values()):
        raise ValueError("nonfinite replay")
    if not np.array_equal(raw["base"], raw["gap"]) or not np.array_equal(
        raw["depth3"], raw["gap3"]
    ):
        raise ValueError("gap mismatch")
    original = raw["base"][:, 3]
    if not np.allclose(original, raw["same"], atol=2e-5, rtol=2e-5) or not np.allclose(
        raw["same"], raw["loop1"], atol=2e-5, rtol=2e-5
    ):
        raise ValueError("identity replay")
    if cut and not (
        np.array_equal(raw["base"], raw["cut"])
        and np.array_equal(raw["swap"], raw["same"])
        and np.array_equal(raw["reverse"], raw["first"])
    ):
        raise ValueError("cut isolation")
    metrics = {}
    for k in ("base", "zero", "shuffle", "gap", "cut"):
        a = raw[k]
        metrics[k] = {
            "direct": score(a[:, :2], targets[:, :2]),
            "xor": score(a[:, 2], targets[:, 2]),
            "two": score(a[:, 3], gold),
        }
    for k in ("same", "reuse", "unrelated", "oracle_direct", "discrete", "forced2"):
        metrics[k] = score(raw[k], gold)
    for k in ("depth3", "gap3", "forced3"):
        metrics[k] = score(raw[k], truth["third_answer"])
    for k in ("first_direct", "isolated"):
        metrics[k] = score(raw[k], truth["y"])
    for k in ("align1", "align2", "used_align1", "used_align2"):
        metrics[k] = float(raw[k].mean(dtype=np.float64))
    for k, v in changed_targets.items():
        metrics[k] = score(raw[k], v)
    orig_ok = hit(original, gold)
    twin_ok = hit(raw["first"], new)
    all_rows = np.ones_like(changed)
    metrics["edits"] = {
        "first_all": ratio(orig_ok & twin_ok, all_rows),
        "first_changed": ratio(orig_ok & twin_ok, changed),
        "second": ratio(orig_ok & hit(raw["second"], changed_targets["second"]), all_rows),
        "unused_flip": ratio(original.argmax(1) != raw["unused"].argmax(1), all_rows),
        "forward": ratio(orig_ok & hit(raw["swap"], new), changed),
        "reverse": ratio(twin_ok & hit(raw["reverse"], gold), changed),
        "unrelated_to_twin": ratio(orig_ok & hit(raw["unrelated"], new), changed),
    }
    fixed = truth["fixed"]
    groups = {"fixed": fixed, "nonfixed": ~fixed}
    for age in ("age1", "age2"):
        for j in range(4):
            groups[f"{age}_quartile{j + 1}"] = truth[age] // 6 == j
    metrics["groups"] = {k: score(original[m], gold[m]) for k, m in groups.items()}
    metrics["stability"] = {}
    for i in LOOPS:
        x = raw[f"state{i}"].astype(np.float64)
        centered = x - x.mean(0)
        eig = np.linalg.eigvalsh(centered.T @ centered).clip(min=0)
        p = eig[eig > 0] / max(eig.sum(), 1e-30)
        err = raw[f"noise_state{i}"] - x
        metrics["stability"][str(i)] = {
            "clean": score(raw[f"loop{i}"], gold),
            "noisy": score(raw[f"noise{i}"], gold),
            "flips": int((raw[f"loop{i}"].argmax(1) != original.argmax(1)).sum()),
            "rms_pair_distance": float(np.sqrt(2 * eig.sum() / (len(x) - 1))),
            "effective_rank": float(np.exp(-(p * np.log(p)).sum())) if len(p) else 0.0,
            "noise_rms": float(np.sqrt(np.mean(err**2))),
        }
    return metrics


def paired_interval(diff, seed):
    """Resample whole paired banks. Each bank contributes one two-hop request."""
    rng = np.random.Generator(np.random.PCG64(seed))
    chunks = []
    for _ in range(100):
        indices = rng.integers(len(diff), size=(100, len(diff)), dtype=np.int32)
        chunks.append(diff[indices].mean(1))
    lo, hi = np.quantile(np.concatenate(chunks), [0.025, 0.975])
    return {"delta": float(diff.mean()), "lo": float(lo), "hi": float(hi)}


def decide(metrics, interval):
    bad = [
        f"{arm}.{control}.{task}"
        for arm in ARMS
        for control in ("zero", "shuffle")
        for task in ("direct", "xor", "two")
        if metrics[arm][control][task]["accuracy"] > 0.15
    ]
    main = metrics["B0"]
    base = main["base"]
    edit = main["edits"]
    checks = {
        "direct": base["direct"]["accuracy"] >= 0.95,
        "xor": base["xor"]["accuracy"] >= 0.90,
        "two": base["two"]["accuracy"] >= 0.85,
        "strict_switch": edit["first_changed"]["rate"] >= 0.75,
        "collateral": edit["unused_flip"]["rate"] <= 0.05,
        "address_forward": edit["forward"]["rate"] >= 0.70,
        "address_reverse": edit["reverse"]["rate"] >= 0.70,
        "trained_cut": interval["delta"] >= 0.05 and interval["lo"] > 0,
        "inference_cut": base["two"]["accuracy"] > main["cut"]["two"]["accuracy"],
    }
    verdict = "invalid" if bad else ("screen_pass" if all(checks.values()) else "screen_miss")
    return {
        "verdict": verdict,
        "failed_controls": bad,
        "checks": checks,
        "paired": interval,
        "metrics": metrics,
    }


def recount(test, arms, seed):
    metrics = {name: summarize(test, arms[name], name == "B0-cut") for name in ARMS}
    gold = labels(test)["targets"][:, 3]
    b, c = (hit(arms[name]["base"][:, 3], gold).astype(np.int8) for name in ARMS)
    return decide(metrics, paired_interval(b - c, seed))
