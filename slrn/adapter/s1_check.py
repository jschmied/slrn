"""Cross-check cached execution against a fresh, stock Qwen2 suffix with a hook."""

import math
from dataclasses import replace

import torch
from torch.nn import functional as F

from .bench import require
from .hook import identical, relative, serial
from .s1_fit import gradients, labels
from .s1_model import Adapter, cache, gather, logits, norm, question_inputs, tap


def direct(model, inputs, adapter=None, state=None):
    ids, pos, ends = inputs

    def inject(module, args, h):
        return adapter(h, norm(model), state)

    handle = None
    if adapter is not None:
        handle = model.model.layers[tap(model) - 1].register_forward_hook(inject)
    try:
        h = model.model(ids, position_ids=pos, use_cache=False).last_hidden_state
        return model.lm_head(gather(h, ends)).float()
    finally:
        if handle is not None:
            handle.remove()


@torch.no_grad()
def check_inputs(model, cases, features, values):
    ids = question_inputs(cases, model.device)
    relabelled = [replace(c, row=replace(c.row, targets=tuple(c.targets("edited")))) for c in cases]
    require(
        all(
            identical(x, y)
            for x, y in zip(ids, question_inputs(relabelled, model.device), strict=True)
        ),
        "label-dependent query",
    )
    changed = [
        replace(c, row=replace(c.row, original=c.wrong(), targets=tuple(c.targets("edited"))))
        for c in cases
    ]
    other = question_inputs(changed, model.device)
    require(
        all(identical(x, y) for x, y in zip(ids, other, strict=True)), "suffix depends on label"
    )
    require(
        not torch.equal(labels(cases, values), labels(changed, values)), "inert label perturbation"
    )
    stock = direct(model, ids)
    require(identical(stock, logits(model, features.questions)), "cached stock mismatch")
    repeated = cache(model, cases)
    require(
        identical(repeated.writes["original"], features.writes["original"])
        and identical(repeated.questions.hidden, features.questions.hidden),
        "unstable features",
    )
    add, delta = [Adapter(model, k) for k in ("GADD", "GDELTA")]
    writes = features.writes["original"][:, 0, :1]
    require(
        all(torch.equal(x, y) for x, y in zip(add.parameters(), delta.parameters(), strict=True)),
        "gated init mismatch",
    )
    require(
        torch.equal(add.scan(add.extract(writes)), delta.scan(delta.extract(writes))),
        "single-write mismatch",
    )
    return ids, stock, repeated


def check_arm(model, adapter, cases, features, values, reference):
    inputs, stock, repeated = reference
    q = features.questions
    with torch.no_grad():
        attn = model.model.layers[tap(model)].self_attn
        dim = adapter.key.out_features
        for name, proj in (("key", attn.k_proj), ("value", attn.v_proj), ("query", attn.q_proj)):
            if hasattr(adapter, name):
                part = getattr(adapter, name)
                require(
                    torch.equal(part.weight, proj.weight[:dim].float())
                    and (part.bias is None or torch.equal(part.bias, proj.bias[:dim].float())),
                    "head copy mismatch",
                )
        require(torch.equal(adapter.output.weight, attn.o_proj.weight[:, :dim].float()), "O copy")
        items = adapter.extract(features.writes["original"][:, int(adapter.diagnostic == "MARK")])
        state = adapter.scan(items)
        diff = relative(state, serial(adapter.arm, items))
        require(diff <= 1e-5, "serial mismatch")
        reverse = adapter.scan(tuple(t.flip(1) for t in items))
        x = norm(model)(q.delimiters())
        order = relative(adapter.read(x, reverse), adapter.read(x, state))
        require(
            math.isfinite(order) and (adapter.arm == "GDELTA" or order <= 1e-5), "order mismatch"
        )
        empty = adapter.scan(tuple(t[:, :0] for t in items))
        require(torch.count_nonzero(empty).item() == 0, "nonzero reset")
        require(
            identical(stock, logits(model, q, adapter, None))
            and identical(stock, logits(model, q, adapter, empty)),
            "off/zero drift",
        )
        first = logits(model, q, adapter, state)
        changed = state.clone()
        changed[0] = state[1]
        second = logits(model, q, adapter, changed)
        require(
            identical(first[8:], second[8:]) and not identical(first[:8], second[:8]),
            "predecessor leak or inert perturbation",
        )
    target = labels(cases, values)
    adapter.zero_grad(set_to_none=True)
    cached = logits(model, q, adapter, adapter.state(features))
    loss = F.cross_entropy(cached, target)
    loss.backward()
    norms = gradients(adapter)
    require(all(0 < x < math.inf for x in norms.values()), "inactive gradient")
    grads = [p.grad.clone() for p in adapter.parameters()]
    adapter.zero_grad(set_to_none=True)
    fresh = direct(model, inputs, adapter, adapter.state(repeated))
    other = F.cross_entropy(fresh, target)
    require(
        identical(fresh, cached) and torch.equal(loss, other) and math.isfinite(loss.item()),
        "cached logits/loss drift",
    )
    other.backward()
    errors = [
        relative(p.grad.reshape(1, -1), g.reshape(1, -1))
        for p, g in zip(adapter.parameters(), grads, strict=True)
    ]
    require(all(e <= 1e-4 for e in errors), "cached gradient drift")
    return {
        "gradients": norms,
        "gradient_relative": max(errors),
        "loss": loss.item(),
        "serial_relative": diff,
        "reverse_relative": order,
        "reset_exact": True,
        "predecessor_exact": True,
        "bypass_exact": True,
        "zero_exact": True,
        "cached_exact": True,
    }
