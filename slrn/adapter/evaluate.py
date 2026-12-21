"""One causal prefix per variant, eight mutually isolated branches, no generation."""

import torch

from .bench import COUNT, require


@torch.no_grad()
def full_context(model, row):
    device = model.device
    prefixes = torch.tensor([row.original + row.gap, row.edited + row.gap], device=device)
    length = prefixes.shape[1]
    # Two distinct prefixes in batch. Do not materialize vocabulary logits here.
    kv = model.model(prefixes, use_cache=True).past_key_values
    parts, branches, positions, ends = [], [], [], []
    for i, question in enumerate(row.suffixes):
        parts.extend(question)
        branches.extend([i] * len(question))
        positions.extend(range(length, length + len(question)))
        ends.append(len(parts) - 1)
    ids = torch.tensor(parts, device=device)[None].expand(2, -1)
    pos = torch.tensor(positions, device=device)[None]
    branch = torch.tensor(branches, device=device)
    mask = torch.ones(len(parts), length + len(parts), device=device, dtype=torch.bool)
    mask[:, length:] = (branch[:, None] == branch[None, :]).tril()
    # Qwen SDPA accepts a prepared 4-D boolean keep mask. Cache is local to this pair.
    return model(
        ids,
        position_ids=pos,
        attention_mask={"full_attention": mask[None, None]},
        past_key_values=kv,
        use_cache=True,
        logits_to_keep=torch.tensor(ends, device=device),
    ).logits


def score(logits, row, values):
    require(logits.shape[:2] == (2, 8) and torch.isfinite(logits).all().item(), "invalid logits")
    logits = logits.float()
    limited = logits.index_select(-1, values)
    targets = torch.tensor([row.targets, row.targets], device=logits.device)
    targets[1, row.change] = row.new

    def measure(x, y):
        gold = x.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        return {"top": x.argmax(-1).tolist(), "nll": (x.logsumexp(-1) - gold).tolist()}

    return {"restricted": measure(limited, targets), "full": measure(logits, values[targets])}


def aggregate(rows, scores, values):
    require(len(rows) == len(scores) == COUNT, "incomplete dev cell")
    result = {}
    for space in ("restricted", "full"):
        correct = switch = flips = 0
        orig_nll = edited_nll = 0.0
        for row, s in zip(rows, scores, strict=True):
            a, b = s[space]["top"]
            j = row.change
            answers = row.targets if space == "restricted" else [values[x] for x in row.targets]
            new = row.new if space == "restricted" else values[row.new]
            correct += sum(x == y for x, y in zip(a, answers, strict=True))
            switch += int(a[j] == answers[j] and b[j] == new)
            flips += sum(x != y for i, (x, y) in enumerate(zip(a, b, strict=True)) if i != j)
            nll_a, nll_b = s[space]["nll"]
            orig_nll += sum(nll_a)
            edited_nll += sum(nll_b)
        result[space] = {
            "original_correct": correct,
            "original_accuracy": correct / (8 * COUNT),
            "strict_count": switch,
            "strict_switch": switch / COUNT,
            "collateral_flips": flips / (7 * COUNT),
            "original_nll": orig_nll / (8 * COUNT),
            "edited_nll": edited_nll / (8 * COUNT),
        }
    r = result["restricted"]
    result["pass"] = (
        5 * r["original_correct"] >= 4 * 8 * COUNT and 5 * r["strict_count"] >= 4 * COUNT
    )
    return result
