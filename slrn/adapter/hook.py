"""Check the real L/L+1 boundary using isolated suffix forwards, without updating weights."""

import torch
from torch.nn import functional as F

from .bench import require
from .memory import ARMS, Memory


@torch.no_grad()
def extract_writes(model, layer, rows):
    # Original and edited versions of one history, before the G-off gap.
    device = model.device
    x = torch.tensor([rows.original, rows.edited], device=device)
    pos = torch.arange(x.size(1), device=device)[None]
    return lower(model, layer, x, pos, list(rows.writes))


@torch.no_grad()
def lower(model, layer, x, pos, indices):
    base = model.model
    h = base.embed_tokens(x)
    rope = base.rotary_emb(h, pos)
    for block in base.layers[:layer]:
        # Qwen SDPA with no attention mask applies causal attention.
        h = block(h, position_ids=pos, position_embeddings=rope, use_cache=False)
    return base.layers[layer].input_layernorm(h[:, indices])


def suffix(model, layer, ids, pos, memory=None, state=None):
    if memory is None:
        return model(ids, position_ids=pos, use_cache=False, logits_to_keep=1).logits
    norm = model.model.layers[layer].input_layernorm

    def inject(module, args, h):
        return memory(h, norm, state)

    handle = model.model.layers[layer - 1].register_forward_hook(inject)
    try:
        # No write/gap KV, masks, or hidden features enter this forward.
        return model(ids, position_ids=pos, use_cache=False, logits_to_keep=1).logits
    finally:
        handle.remove()


def serial(arm, items):
    """Independent, unbatched reference, one outer product per write."""
    result = []
    for history in zip(*items, strict=True):
        k, v, _ = history
        state = k.new_zeros(k.size(-1), v.size(-1))
        for key, value, beta in zip(*history, strict=True):
            if arm == "GDELTA":
                value = value - key @ state
            state = state + torch.outer(key, beta * value)
        result.append(state)
    return torch.stack(result)


def relative(a, b):
    # Worst per-history relative Frobenius error.
    a, b = a.flatten(1), b.flatten(1)
    return ((a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-12)).max().item()


def identical(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def probe(model, rows, values):
    require(
        not model.training and not any(p.requires_grad for p in model.parameters()),
        "unfrozen backbone",
    )
    layer = model.config.num_hidden_layers // 2
    width = model.config.hidden_size
    dim = width // model.config.num_attention_heads
    device = model.device
    require(model.config._attn_implementation == "sdpa", "probe requires SDPA")
    features = extract_writes(model, layer, rows)
    ids = torch.tensor([rows.suffixes[rows.change]], device=device)
    pos = (torch.arange(ids.size(1), device=device) + len(rows.original) + len(rows.gap))[None]
    label = torch.tensor([values[rows.targets[rows.change]]], device=device)
    query = lower(model, layer, ids, pos, [-1])
    stock = suffix(model, layer, ids, pos)
    require(torch.isfinite(stock).all().item(), "invalid stock logits")
    report = {}
    for arm in ARMS:
        torch.manual_seed(3883)
        memory = Memory(arm, width, dim).float().to(device)
        items = memory.extract(features)
        state = memory.scan(items)
        with torch.no_grad():
            reference = serial(arm, items)
            diff = relative(state, reference)
            require(diff <= 1e-5, "batched/serial mismatch")
            reverse = memory.scan(tuple(x.flip(1) for x in items))
            # Fixed real query features from the suffix alone, with its shifted positions.
            read = memory.read(query, state)
            order = relative(memory.read(query, reverse), read)
            require(torch.isfinite(read).all().item() and order < float("inf"), "invalid read")
            if arm != "GDELTA":
                require(order <= 1e-5, "additive order mismatch")
            off = suffix(model, layer, ids, pos, memory, None)
            zero = suffix(model, layer, ids, pos, memory, torch.zeros_like(state[:1]))
            require(identical(stock, off) and identical(off, zero), "bypass/zero changed bits")
            # Keep row 1 fixed and change its predecessor in the same batch.
            pair = ids.expand(2, -1)
            first = suffix(model, layer, pair, pos, memory, state)
            again = suffix(model, layer, pair, pos, memory, state[1:].expand_as(state))
            require(identical(first[1], again[1]), "predecessor changed suffix")
            require(not identical(first[0], again[0]), "inert predecessor perturbation")
            empty = memory.scan(tuple(x[:, :0] for x in items))
            require(torch.count_nonzero(empty).item() == 0, "nonzero initial state")
        logits = suffix(model, layer, ids, pos, memory, state[:1])
        require(not identical(logits, stock), "inactive injection")
        loss = F.cross_entropy(logits[:, 0].float(), label)
        require(torch.isfinite(loss).item(), "invalid loss")
        loss.backward()
        norms = {}
        for name, p in memory.named_parameters():
            require(p.grad is not None, f"{arm}.{name} detached")
            norm = p.grad.norm().item()
            require(0 < norm < float("inf"), f"{arm}.{name} invalid gradient")
            norms[name] = norm
        require(all(p.grad is None for p in model.parameters()), "backbone gradient")
        report[arm] = {
            "gradient_norms": norms,
            "serial_relative": diff,
            "reverse_read_relative": order,
            "bypass_exact": True,
            "zero_exact": True,
            "predecessor_exact": True,
            "reset_exact": True,
            "parameters": sum(p.numel() for p in memory.parameters()),
        }
    return {"layer": layer, "dim": dim, "arms": report}
