"""Frozen T0 validation cross. Observe the actual projections without changing attention."""

import math
from collections import defaultdict
from itertools import batched

import torch

from data.synthetic import LOADS, WRITE
from slrn.attention import rope

from .screen import _scores

FOCUS = (1, 2, 16)
# Original pilot screening and CG-K controls, keyed by validation seed.
# Each value is the exact number correct and mean query NLL.
DIAGONALS = {
    "11": {
        "far/1": [1000, 0.026309166284278034],
        "far/2": [1996, 0.03817946139583364],
        "far/4": [3987, 0.05401149412500672],
        "far/8": [7942, 0.0809007717766799],
        "far/16": [7894, 0.1171783124167705],
        "far/32": [7793, 0.1954902680706],
        "far/64": [7541, 0.37919678485393526],
        "far/128": [7239, 0.6321321695107035],
        "near/1": [1000, 0.025943013150244953],
        "near/2": [1998, 0.03071379115525633],
        "near/4": [3994, 0.03539831383351702],
        "near/8": [7986, 0.039247639613691716],
        "near/16": [7969, 0.053747380467946644],
        "near/32": [7939, 0.07761547335109208],
        "near/64": [7848, 0.14476672473968938],
        "near/128": [7773, 0.20886398894363084],
    },
    "52": {
        "far/1": [1000, 0.1482149731963873],
        "far/2": [1300, 1.6260754401870072],
        "far/4": [1477, 3.0999133704490958],
        "far/8": [1577, 4.196301091210916],
        "far/16": [838, 4.870546365695074],
        "far/32": [419, 5.324261028047651],
        "far/64": [222, 5.543078335955739],
        "far/128": [100, 5.639517880916595],
        "near/1": [1000, 0.14835149141773582],
        "near/2": [1939, 0.3121656399667263],
        "near/4": [3598, 0.651678516400978],
        "near/8": [6280, 1.1839420971875079],
        "near/16": [5078, 1.9272104925774038],
        "near/32": [3468, 2.9387780392742715],
        "near/64": [1905, 3.9907976808152164],
        "near/128": [913, 4.788512683682144],
    },
}


def _ranks(query, keys, visible, source):
    """[Q,4,D] queries, [Q,2,L,D] rotated keys, [Q,L] causal write mask."""
    # GQA maps heads 0,1 to key 0 and heads 2,3 to key 1.
    # Work only on scored queries. Scale and softmax preserve score order.
    scores = (query.unflatten(1, (2, 2)) @ keys.transpose(-2, -1)).flatten(1, 2)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("nonfinite attention scores")
    wanted = scores.gather(2, source[:, None, None].expand(-1, 4, 1))
    # Count the target itself. A tie for best is never credited as unique top one.
    return ((scores >= wanted) & visible[:, None]).sum(2)


def _batch(model, batch):
    samples = [case.sample for case in batch]
    device = next(model.parameters()).device
    public = [s.public() for s in samples]
    inputs = {k: torch.stack([x[k] for x in public]).to(device) for k in public[0]}
    queries = [(i, q) for i, s in enumerate(samples) for q in s.queries]
    rows = [i for i, q in queries]
    times = [q.position for i, q in queries]
    targets = torch.stack([s.targets for s in samples])[rows, times]
    idx = torch.tensor([rows, times], device=device).unbind()
    selected = [j for j, i in enumerate(rows) if samples[i].n_writes in FOCUS]
    offsets = [(rows[j], times[j], queries[j][1].write_position) for j in selected]
    # Capture only the four unrotated query heads, reusing the forward's rotated K cache.
    captures = []
    hooks = []
    if offsets:
        seq, pos, src = torch.tensor(offsets, device=device).unbind(1)

        def capture(_, args, out):
            q = out[seq, pos, :256].reshape(-1, 4, 1, 64)
            captures.append(rope(q, pos[:, None]).squeeze(2))

        hooks = [b.attention.qkv.register_forward_hook(capture) for b in model.blocks]
    try:
        logits, cache = model(**inputs)
    finally:
        for hook in hooks:
            hook.remove()
    if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
        raise FloatingPointError("expected finite FP32 logits")
    answers = _scores(logits[idx].cpu(), targets)
    details = {}
    if offsets:
        time = torch.arange(512, device=device)
        visible = (inputs["kind"][seq] == WRITE) & (time[None] < pos[:, None])
        if not visible.gather(1, src[:, None]).all() or len(captures) != 2:
            raise ValueError("unavailable source or missing projections")
        ranks = []
        for q, block in zip(captures, cache, strict=True):
            if not torch.equal(block.kv.positions, time.expand(len(batch), -1)):
                raise ValueError("expected full ordered T0 cache")
            ranks.append(_ranks(q, block.kv.keys[seq], visible, src))
        values = inputs["value"][seq]
        target = targets[selected].to(device)
        if not torch.equal(values.gather(1, src[:, None]).flatten(), target):
            raise ValueError("target disagrees with write")
        unique = ((values == target[:, None]) & visible).sum(1) == 1
        preds = torch.tensor([answers[j][0] for j in selected], device=device)
        any_write = ((values == preds[:, None]) & visible).any(1)
        fields = torch.stack((visible.sum(1), unique, any_write), 1)
        data = torch.cat((fields, *ranks), 1).tolist()
        details = dict(zip(selected, data, strict=True))
    for j, ((i, q), (pred, target, nll)) in enumerate(zip(queries, answers, strict=True)):
        s = samples[i]
        row = {
            "case_id": batch[i].case_id,
            "cell": f"{s.split}/{s.n_writes}",
            "position": q.position,
            "write_position": q.write_position,
            "target": target,
            "prediction": pred,
            "nll": nll,
        }
        if j in details:
            count, unique, hit, *ranks = details[j]
            if (
                count != q.load_at_query
                or len(ranks) != 8
                or not 1 <= min(ranks) <= max(ranks) <= count
            ):
                raise ValueError("invalid causal load or rank")
            row.update(visible=count, unique=bool(unique), any_write=bool(hit), ranks=ranks)
        yield row


def summarize(rows, diagonal=None):
    """Reconstruct counts from the persisted query records."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["cell"]].append(r)
    loads = LOADS if diagonal is not None else FOCUS
    if set(groups) != {f"{s}/{n}" for s in ("near", "far") for n in loads}:
        raise ValueError("incomplete grid")
    result = {}
    for key, group in groups.items():
        n = int(key.split("/")[1])
        size = len(group)
        if (
            size != 1000 * min(n, 8)
            or len({r["case_id"] for r in group}) != 1000
            or len({(r["case_id"], r["position"]) for r in group}) != size
        ):
            raise ValueError("invalid cell size")
        hits = sum(r["prediction"] == r["target"] for r in group)
        loss = math.fsum(r["nll"] for r in group) / size
        if not math.isfinite(loss):
            raise FloatingPointError("invalid NLL")
        if diagonal is not None:
            correct, nll = DIAGONALS[str(diagonal)][key]
            if hits != correct or abs(loss - nll) > 1e-5:
                raise ValueError(f"diagonal mismatch {diagonal} {key} {hits=} {loss=}")
        cell = {"queries": size, "correct": hits, "nll": loss}
        if n in FOCUS:
            cell["any_write"] = sum(r["any_write"] for r in group)
            eligible = [r for r in group if r["unique"]]
            cell["unique_queries"] = len(eligible)
            cell["unique_correct"] = sum(r["prediction"] == r["target"] for r in eligible)
            cell["unique_any_write"] = sum(r["any_write"] for r in eligible)
            heads = []
            for h in range(8):
                hist = [0] * n
                top_hits = 0
                for r in eligible:
                    rank = r["ranks"][h]
                    if not 1 <= rank <= r["visible"] <= n:
                        raise ValueError("impossible rank")
                    hist[rank - 1] += 1
                    top_hits += int(rank == 1 and r["prediction"] == r["target"])
                heads.append(
                    {"block": h // 4, "head": h % 4, "rank_hist": hist, "top1_correct": top_hits}
                )
            cell["heads"] = heads
        result[key] = cell
    return result


@torch.inference_mode()
def score(model, cases, check):
    for batch in batched(cases, 32):
        check()
        yield from _batch(model, batch)
