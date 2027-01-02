"""R-018 post-10 receivers and independent native-layer reference."""

from contextlib import ExitStack, contextmanager

import torch
from torch import nn
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from .adapter.s1_model import blocks
from .adapter.stage2_trained_foldback_v2 import bridge
from .adapter.stage2_trained_foldback_v2 import inference as inf
from .frozen_study import check

S = 44
OPEN = (11, 19)
ALL = tuple(range(11, 29))


def pos(h):
    return torch.arange(h.size(1), device=h.device).expand(len(h), -1)


class Arm(nn.Module):
    def __init__(self, name, width, seed, lo_seed):
        super().__init__()
        self.name = name
        torch.manual_seed(seed)
        self.bridge = bridge.DualTapFoldbackBridge(width)
        self.low = nn.ModuleDict()
        if name == "L":
            small = bridge.DualTapFoldbackBridge(width, rank=128)
            small.load_state_dict(
                {
                    k: x[tuple(slice(n) for n in v.shape)].clone()
                    for (k, v), x in zip(
                        small.state_dict().items(), self.bridge.state_dict().values(), strict=True
                    )
                }
            )
            self.bridge = small
            torch.manual_seed(lo_seed)
            for j in range(11, 17):
                for proj in ("q_proj", "o_proj"):
                    layer = nn.Sequential(
                        nn.Linear(width, 16, bias=False), nn.Linear(16, width, bias=False)
                    )
                    nn.init.zeros_(layer[1].weight)
                    self.low[f"{j}_{proj}"] = layer
        if width == 1536:
            check(
                sum(x.numel() for x in self.parameters()) == (5906048 if name == "L" else 5906176),
                "parameters",
            )


@contextmanager
def adapters(lm, arm):
    with ExitStack() as stack:
        if arm is not None:
            for name, mod in arm.low.items():
                j, proj = name.split("_", 1)
                layer = getattr(lm.model.layers[int(j) - 1].self_attn, proj)

                def add(_, args, out, m=mod):
                    return out + m(args[0].float()).to(out.dtype)

                stack.enter_context(layer.register_forward_hook(add))
        yield


def patched(x, z):
    h = x.clone()
    h[:, S] = z.to(x.dtype)
    return h


def raw(lm, h):
    return blocks(lm.model, lm.model.layers[10:], h, pos(h))


def project(lm, x, *, training=False):
    t = lm.model.norm(x)
    if training:
        return t, lm.lm_head(t).float()
    y = torch.nn.functional.linear(t.float(), getattr(lm, "_r018_head", lm.lm_head.weight).float())
    if not torch.is_grad_enabled() and getattr(lm, "_ties", None) is not None:
        b = lm.lm_head(t).topk(2, -1).values
        fp = y.topk(2, -1).values
        check(torch.isfinite(y).all() and (fp[..., 0] > fp[..., 1]).all(), "smoke FP32 score")
        lm._ties[0] += (b[..., 0] == b[..., 1]).sum()
        lm._ties[1] += b.numel() // 2
    return t, y


def capture(lm, h, replace=None):
    """Ordinary Qwen forward. Observe or intervene at native K/V projections."""
    cache = []
    with ExitStack() as stack:
        for j, layer in enumerate(lm.model.layers[10:]):
            for k, proj in enumerate((layer.self_attn.k_proj, layer.self_attn.v_proj)):

                def hook(_, args, out, i=j, t=k):
                    if replace is not None:
                        return patched(out, replace[:, i, t])
                    cache.append(out[:, S].clone())

                stack.enter_context(proj.register_forward_hook(hook))
        y = raw(lm, h)
    if replace is not None:
        return y
    return torch.stack(cache, 1).reshape(len(h), 18, 2, -1)


@torch.no_grad()
def cache(lm, rows, word, micro=64):
    uniq = list(dict.fromkeys(map(tuple, rows)))
    lut = {x: j for j, x in enumerate(uniq)}
    idx = torch.tensor([lut[tuple(x)] for x in rows], device=lm.device)
    xs = []
    refs = []
    for j in range(0, len(uniq), micro):
        batch = uniq[j : j + micro]
        x = inf.encode_h2_prefix_h10(lm, batch, depth=10)
        w = inf.encode_h2_prefix_h10(
            lm, [list(b[:S]) + [word] + list(b[S + 1 :]) for b in batch], depth=10
        )
        xs.append(x)
        refs.append(torch.cat([capture(lm, x), capture(lm, w)[:, :, :1]], 2))
    return torch.cat(xs), torch.cat(refs), idx


def direction(k, u, w, d):
    a = k.float().reshape(len(k), -1, d)
    t = a + w.float().reshape_as(a) - u.float().reshape_as(a)
    n = a.norm(dim=-1, keepdim=True)
    den = t.norm(dim=-1, keepdim=True)
    # Propagate invalid norms to the batch finite check, without per-layer synchronization.
    return (
        (t * torch.where((n > 0) & (den > 0) & torch.isfinite(n + den), n / den, float("nan")))
        .reshape_as(k)
        .to(k.dtype)
    )


def split(lm, x, z, refs, sites=OPEN, typed=True):
    donor = capture(lm, patched(x, z))
    pairs = []
    for i, j in enumerate(ALL):
        if j not in sites:
            pairs.append(refs[:, i, :2])
            continue
        k, v = donor[:, i].unbind(1)
        if typed:
            shape = (len(x), lm.config.num_key_value_heads, -1)
            original = k.float().reshape(shape)
            a = (
                original
                + refs[:, i, 2].float().reshape(shape)
                - refs[:, i, 0].float().reshape(shape)
            )
            k = (a * (original.norm(dim=2) / a.norm(dim=2)).unsqueeze(-1)).reshape_as(k).to(k.dtype)
        pairs.append(torch.stack([k, v], 1))
    return capture(lm, x, torch.stack(pairs, 1))


def carrier(lm, x, z, refs, sites=OPEN, typed=True, swap=None, detach=None, trace=None, fault=None):
    base = lm.model
    h = patched(x, z)
    positions = pos(h)
    mask = create_causal_mask(
        config=base.config,
        input_embeds=h,
        attention_mask=None,
        cache_position=positions[0],
        past_key_values=None,
        position_ids=positions,
    )
    rope = base.rotary_emb(h, positions)
    for i, layer in enumerate(base.layers[10:]):
        j = i + 11
        a = layer.self_attn
        t = layer.input_layernorm(h)
        d = a.head_dim

        def heads(u, width=d):
            return u.view(*u.shape[:2], -1, width).transpose(1, 2)

        q = heads(a.q_proj(t))
        k = a.k_proj(t)
        v = a.v_proj(t)
        neutral, nv, w = refs[:, i].unbind(1)
        if j in sites:
            key, val = k[:, S], v[:, S]
            if typed:
                key = direction(key, neutral, w, d)
            if detach == j:
                key, val = key.detach(), val.detach()
            if swap == j:
                key, val = (
                    key.view(-1, 2, key.size(1)).flip(1).reshape_as(key),
                    val.view(-1, 2, val.size(1)).flip(1).reshape_as(val),
                )
        else:
            key, val = neutral, nv
        col = S + int(fault == "column")
        kk = k.clone()
        vv = v.clone()
        kk[:, col] = key
        vv[:, col] = val
        qr, kr = apply_rotary_pos_emb(q, heads(kk), *rope)
        _, kd = apply_rotary_pos_emb(q, heads(k), *rope)
        if fault == "rope":
            _, kr = apply_rotary_pos_emb(q, kr, *rope)
        if trace is not None:
            with torch.no_grad():
                scores = (
                    qr[:, :, -1:].float() * kr.repeat_interleave(a.num_key_value_groups, 1).float()
                ).sum(-1) * a.scaling
                trace.append(
                    torch.stack(
                        [
                            key.float().norm(dim=-1),
                            val.float().norm(dim=-1),
                            scores.softmax(-1)[:, :, S].mean(1),
                        ],
                        1,
                    )
                )
        # Same causal SDPA shape twice preserves native BF16 kernel selection.
        # Only row 44 of the donor pass survives. Its causal support is 0..44.
        out = sdpa_attention_forward(a, qr, kr, heads(vv), mask, scaling=a.scaling)[0]
        self_read = sdpa_attention_forward(a, qr, kd, heads(v), mask, scaling=a.scaling)[0]
        h = h + a.o_proj(patched(out, self_read[:, S]).reshape_as(h))
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        if fault == "leak":
            h[:, S + 1 :] = h[:, S : S + 1]
    return h


def receive(lm, arm, x, z, refs=None, **kw):
    if arm and arm.name == "C":
        h = carrier(lm, x, z, refs, **kw)
    else:
        with adapters(lm, arm):
            h = raw(lm, patched(x, z) if z is not None else x)
    return project(lm, h[:, -1], training=arm is not None and arm.training)


def audit(lm, x, z, refs):
    z = z.detach().float().requires_grad_()

    def compare(u, v):
        a, b = [project(lm, y[:, -1])[1] for y in (u, v)]
        gap = (a - b).abs().max().item()
        check(gap <= 0.05 and torch.equal(a.argmax(1), b.argmax(1)), "receiver logits")
        return gap

    def grad(y):
        logits = project(lm, y[:, -1])[1]
        g = torch.autograd.grad(logits.square().mean(), z)[0]
        check(torch.isfinite(g).all() and g.norm() > 0, "gradient")
        return g

    trace = []
    live = carrier(lm, x, z, refs, trace=trace)
    ref = split(lm, x, z, refs)
    gap = compare(live, ref)
    g = grad(live)
    rg = grad(ref)
    rel = ((g - rg).norm() / rg.norm()).item()
    check(rel <= 0.01, "split gradient")
    for j in OPEN:
        check(not torch.equal(grad(carrier(lm, x, z, refs, detach=j)), g), "missing read")
    with torch.no_grad():
        full = compare(carrier(lm, x, z, refs, ALL, False), raw(lm, patched(x, z)))
        closed = carrier(lm, x, z, refs, ())[:, S + 1 :]
        empty = compare(closed, raw(lm, x)[:, S + 1 :])
        check(torch.equal(closed, carrier(lm, x, z.flip(0), refs, ())[:, S + 1 :]), "closed leak")
        for fault in ("column", "rope", "leak"):
            bad = carrier(lm, x, z, refs, fault=fault)
            check(not torch.equal(bad[:, S + 1 :], ref[:, S + 1 :]), "undetected " + fault)
    return {
        "logits": gap,
        "gradient": rel,
        "opened": full,
        "closed": empty,
        "trace": torch.stack(trace).tolist(),
    }
