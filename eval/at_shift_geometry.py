"""One-thread CPU checks for the two A-T query-shift controls. No data streams."""

import math
import platform
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from itertools import combinations, pairwise
from pathlib import Path
from unittest.mock import patch

import torch

from data import at_shift, synthetic
from data.synthetic import QUERY, TIME, WRITE, _events, change_offset
from slrn import at_shift_model, attention, model
from slrn.at_shift_model import ShiftModel
from slrn.model import ToyModel, query_loss

_GRIDS = {"near": (8, 16, 24, 31), "seen": (128, 160, 192, 224)}
_TIMES = (384, 511)


@contextmanager
def _cpu():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with (
            torch.device("cpu"),
            torch.autocast("cpu", enabled=False),
            torch.random.fork_rng(devices=[]),
        ):
            if torch.get_default_dtype() != torch.float32:
                raise ValueError("A-T checks require FP32")
            torch.random.default_generator.manual_seed(at_shift.SEED)
            yield
    finally:
        if threads != 1:
            torch.set_num_threads(threads)


def _record(digest):
    files = (
        __file__,
        model.__file__,
        at_shift_model.__file__,
        attention.__file__,
        synthetic.__file__,
    )
    return {
        "passed": True,
        "source_sha256": {
            path.name: sha256(path.read_bytes()).hexdigest() for path in map(Path, files)
        },
        "config": {
            "seed": at_shift.SEED,
            "grids": {k: list(v) for k, v in _GRIDS.items()},
            "times": list(_TIMES),
            "task": "A-T",
            "query_shift": True,
        },
        "environment": {
            "device": "cpu",
            "threads": torch.get_num_threads(),
            "dtype": "float32",
            "torch": str(torch.__version__),
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "input_sha256": digest.hexdigest(),
    }


def _update(digest, inputs):
    for name, x in sorted(inputs.items()):
        digest.update(f"{name}:{tuple(x.shape)}:".encode())
        digest.update(x.numpy().astype("<i8", copy=False).tobytes())


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _exact(actual, expected, name):
    _check(actual.dtype == expected.dtype and torch.equal(actual, expected), name)


def _error(actual, expected, name, atol=2e-5, rtol=2e-5):
    _check(actual.shape == expected.shape, name)
    delta = (actual.double() - expected.double()).abs()
    _check((delta <= atol + rtol * expected.abs()).all() and delta.isfinite().all(), name)
    return delta.max().item()


def _batch(samples):
    return {k: torch.stack([x.public()[k] for x in samples]) for k in samples[0].public()}


def _history(t, split, ages, labels):
    # Both immediate neighbours compete, including the age-32 key just outside T1.
    writes = {t - d: (TIME, v) for d, v in zip(ages, labels, strict=True)}
    rivals = [d + step for d in ages for step in (-1, 1)]
    for d in rivals:
        writes[t - d] = TIME, 0xA5
    return _events(512, writes, {t: t - ages[0]}, split, ages, rivals)


def _requests(t, split, ages):
    distinct = [0, 255, 0x5A][: len(ages)]
    swapped = distinct.copy()
    swapped[0], swapped[1] = distinct[1], distinct[0]
    for labels in (distinct, swapped, [255] * len(ages)):
        original = _history(t, split, ages, labels)
        for d, label in zip(ages, labels, strict=True):
            sample = original if d == ages[0] else change_offset(original, d)
            _check(sample.lag[t] == d and sample.value[t - d] == label, "fixture request")
            for name in ("kind", "key", "value"):
                _exact(getattr(sample, name), getattr(original, name), "changed history")
            yield sample


def _constructed(variant):
    """One active head, two hexadecimal digits and an otherwise identity residual path."""
    net = ShiftModel(variant).eval()
    for p in net.parameters():
        p.zero_()
    # Channels 0:32 encode the write. Keep ||x||² = 3 even for filler and query.
    classes = torch.arange(256)
    high, low = classes // 16, 16 + classes % 16
    net.value.weight[classes, high] = net.value.weight[classes, low] = 1
    net.fields.weight[:32, 256:288] = torch.eye(32)
    net.kind.weight[:, 32] = 1
    net.kind.weight[[0, QUERY], 33:35] = 1
    block = net.blocks[0]
    block.norm.weight.fill_(math.sqrt(3 / 256 + block.norm.eps))
    projection = block.attention.qkv.weight
    projection[:32, 32] = projection[256:288, 32] = 3
    projection[384:416, :32] = torch.eye(32)
    # Reserve channels 64:96 for the result, untouched by the write embedding.
    block.attention.out.weight[64:96, :32] = torch.eye(32)
    net.head[0].weight.fill_(1)
    net.head[1].weight[classes, 64 + high] = net.head[1].weight[classes, 64 + low] = 1
    return net


def _scalar():
    frequencies = [10000.0 ** (-2 * j / 64) for j in range(32)]
    gaps = [9 / 8 * math.fsum(1 - math.cos(e * w) for w in frequencies) for e in range(512)]
    bound = 1 / (1 + 2 * math.fsum(math.exp(-g) for g in gaps[1:]))
    _check(math.isfinite(bound) and bound > 0.61, "rotary lower bound")
    angles = torch.outer(torch.arange(512).double(), torch.tensor(frequencies, dtype=torch.double))
    layout = 3 * torch.cat((angles.cos(), angles.sin()), -1)
    return bound, torch.tensor(gaps, dtype=torch.double), layout


def _observe(net, inputs, t):
    """Read the actual first-head SDPA arguments and result without changing the forward."""
    sdpa = attention.scaled_dot_product_attention
    calls = []

    def observe(q, k, v, **kwargs):
        y = sdpa(q, k, v, **kwargs)
        calls.append((q[:, 0, t], k[:, 0], v[:, 0], kwargs["attn_mask"][:, 0, t], y[:, 0, t]))
        return y

    with patch.object(attention, "scaled_dot_product_attention", observe):
        logits, _ = net(**inputs)
    _check(len(calls) == 2 and logits.isfinite().all(), "missing or invalid attention evidence")
    q, k, v, mask, read = calls[0]
    scores = (q[:, None] * k).sum(-1) / 8
    probabilities = scores.masked_fill(~mask, -torch.inf).softmax(-1)
    _error(read, (probabilities[..., None] * v).sum(1), "SDPA read", 1e-5, 0)
    return logits[:, t], q, k, mask, probabilities


def _visible(net, inputs, t, gaps, layout):
    logits, q, k, mask, probabilities = _observe(net, inputs, t)
    target = t - inputs["lag"][:, t]
    positions = torch.arange(512)
    allowed = positions <= t
    if net.variant == "T1":
        allowed &= t - positions < 32
    _exact(mask, allowed.expand_as(mask), "query mask")
    # Account for rounding of absolute FP32 angles up to 511 radians. Check
    # every j and j+32 separately, then the much tighter probability tolerance.
    _error(q, layout[target], "split-half query", 2e-4, 0)
    _error(k, layout.expand_as(k), "split-half keys", 2e-4, 0)
    scores = -gaps[(positions - target[:, None]).abs()]
    reference = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
    error = _error(probabilities, reference, "masked probabilities", 1e-5, 0)
    _exact(probabilities.argmax(1), target, "shifted target peak")
    labels = inputs["value"][torch.arange(len(target)), target]
    _exact(logits.argmax(1), labels, "digit decoding")
    return error, probabilities.amax(1).min().item()


def _negative_controls(net, inputs, t):
    def reverse(module, args, kwargs):
        kwargs["query_lag"] = -kwargs["query_lag"]

    def remove(module, args, kwargs):
        kwargs["query_lag"] = None

    failures = {}
    for name, hook in (("reversed", reverse), ("removed", remove)):
        with net.blocks[0].attention.register_forward_pre_hook(hook, with_kwargs=True):
            probabilities = _observe(net, inputs, t)[-1]
        target = t - inputs["lag"][:, t]
        failures[name] = (probabilities.argmax(1) != target).sum().item()
        _check(failures[name] > 0, f"{name} shift retained all target peaks")
    return failures


@torch.no_grad()
def geometry():
    """Verify the binary64 bound and every visible pair/triple at both endpoints."""
    with _cpu():
        digest = sha256()
        bound, gaps, layout = _scalar()
        results = {}
        for variant, split in (("T0", "near"), ("T0", "seen"), ("T1", "near")):
            net = _constructed(variant)
            if variant == "T0" and split == "near":
                controls = _batch(list(_requests(384, "near", (8, 31))))
                _update(digest, controls)
                failures = _negative_controls(net, controls, 384)
            for size in (2, 3):
                count, maximum, minimum = 0, 0.0, 1.0
                for t in _TIMES:
                    for ages in combinations(_GRIDS[split], size):
                        inputs = _batch(list(_requests(t, split, ages)))
                        _update(digest, inputs)
                        error, peak = _visible(net, inputs, t, gaps, layout)
                        maximum, minimum = max(maximum, error), min(minimum, peak)
                        count += len(inputs["kind"])
                _check(count == 3 * size * 2 * math.comb(4, size), "missing geometry requests")
                _check(minimum >= bound - 1e-5, "target below rotary bound")
                results[f"{variant}/{split}/{size}"] = {
                    "correct": count,
                    "requests": count,
                    "max_probability_error": maximum,
                    "min_target_probability": minimum,
                }
        return {
            **_record(digest),
            "bound": bound,
            "cells": results,
            "negative_control_misses": failures,
        }


def _packed(*, alternate=False):
    near = _history(384, "near", (31, 8), (0, 255))
    seen = _history(511, "seen", (128, 224), (41, 97))
    if alternate:
        near, seen = change_offset(near, 8), change_offset(seen, 224)
    inputs = _batch([near, seen])
    valid = torch.ones_like(inputs["kind"], dtype=torch.bool)
    valid[0, 40:47] = valid[0, 390:] = valid[1, 205:211] = False
    reset = torch.zeros_like(valid)
    reset[0, 100] = reset[1, 110] = reset[0, 41] = True
    inputs["kind"][:, 12] = WRITE
    inputs["key"][:, 12] = TIME
    inputs["value"][:, 12] = 9
    # Neither a padded query nor junk off-query lags may affect either block.
    inputs["kind"][0, 41] = QUERY
    inputs["lag"][inputs["kind"] != QUERY] = 8
    inputs["lag"][0, 41] = 31
    return dict(inputs, valid=valid, reset=reset)


def _coordinates(inputs):
    """Number live tokens separately inside each reset-delimited document."""
    valid = inputs["valid"]
    pos = torch.empty_like(inputs["kind"])
    doc = torch.empty_like(pos)
    for i, row in enumerate(inputs["reset"] & valid):
        cuts = [0, *row.nonzero().flatten().tolist(), row.numel()]
        for n, (lo, hi) in enumerate(pairwise(cuts)):
            doc[i, lo:hi] = n
            pos[i, lo:hi] = valid[i, lo:hi].long().cumsum(0) - 1
    return pos, doc


def _stored(last, width):
    size = min(int(last.max()) + 1, width)
    return (last[:, None] - torch.arange(size).flip(0)).clamp_min(-1)


def _audited_forward(net, inputs, *, shifted, cuts=(0, 512)):
    """Inspect both blocks at each call, including keys carried across a chunk boundary."""
    pos, doc = _coordinates(inputs)
    width = 512 if net.variant == "T0" else 32
    cache, pieces = None, []
    for lo, hi in pairwise(cuts):
        part = {name: x[:, lo:hi] for name, x in inputs.items()}
        live = part["valid"]
        p, documents = pos[:, lo:hi], doc[:, lo:hi]
        prior = _stored(pos[:, lo - 1], width) if lo else p[:, :0]
        prior_doc = doc[:, lo - 1 : lo].expand_as(prior) if lo else prior
        key_pos = torch.cat((prior, p), 1)
        key_doc = torch.cat((prior_doc, documents), 1)
        mask = torch.cat((prior >= 0, live), 1)[:, None, :]
        age = p[:, :, None] - key_pos[:, None, :]
        mask = mask & (documents[:, :, None] == key_doc[:, None, :]) & (age >= 0) & (age < width)
        lag = part["lag"].masked_fill(~live | (part["kind"] != QUERY), 0)
        expected = _stored(p[:, -1], width)
        with (
            patch.object(attention, "rope", wraps=attention.rope) as rotate,
            patch.object(
                attention,
                "scaled_dot_product_attention",
                wraps=attention.scaled_dot_product_attention,
            ) as sdpa,
        ):
            logits, cache = net(**part, cache=cache)
        _check(len(cache) == sdpa.call_count == 2 and rotate.call_count == 4, "attention calls")
        for i, saved in enumerate(cache):
            q, k = rotate.call_args_list[2 * i : 2 * i + 2]
            _exact(q.args[1], p - lag if shifted else p, "query coordinates")
            _exact(k.args[1], p, "key coordinates")
            _exact(sdpa.call_args_list[i].kwargs["attn_mask"], mask[:, None], "causal mask")
            _exact(saved.kv.positions, expected, "stored positions")
            _check(saved.kv.keys.isfinite().all() and saved.kv.values.isfinite().all(), "KV")
        _check(logits.isfinite().all() and not logits[~live].any(), "invalid or padded logits")
        pieces.append(logits)
    return torch.cat(pieces, 1), cache


def _cache_error(actual, reference, *, exact=False):
    maximum = 0.0
    for a, b in zip(actual, reference, strict=True):
        _exact(a.kv.positions, b.kv.positions, "cache positions")
        for name in ("keys", "values"):
            x, y = getattr(a.kv, name), getattr(b.kv, name)
            if exact:
                _exact(x, y, name)
            else:
                maximum = max(maximum, _error(x, y, name))
    return maximum


def _parity(net, inputs, full, saved):
    cuts = (0, 32, 45, 98, 105, 110, 211, 353, 384, 385, 511, 512)
    logits, cache = _audited_forward(net, inputs, shifted=True, cuts=cuts)
    errors = {
        "chunked_logits": _error(logits, full, "cached logits"),
        "chunked_kv": _cache_error(cache, saved),
    }
    maximum = 0.0
    for i, row in enumerate(inputs["reset"] & inputs["valid"]):
        start = row.nonzero().item()
        for lo, hi in ((0, start), (start, 512)):
            live = inputs["valid"][i, lo:hi]
            compact = {
                name: inputs[name][i, lo:hi][live][None] for name in ("kind", "key", "value", "lag")
            }
            alone, _ = net(**compact)
            maximum = max(maximum, _error(alone[0], full[i, lo:hi][live], "packed logits"))
    errors["unpacked_logits"] = maximum
    return errors


def _states(net, inputs):
    states = []

    def capture(module, args, result):
        states.append(result[0])

    with (
        net.blocks[0].register_forward_hook(capture),
        net.blocks[1].register_forward_hook(capture),
    ):
        logits, _ = net(**inputs)
    _check(len(states) == 2 and logits.isfinite().all(), "missing or invalid block output")
    return [*states, logits]


def _edits(net, inputs, full, digest):
    def edit(**changes):
        changed = {k: v.clone() for k, v in inputs.items()}
        for name, (index, value) in changes.items():
            changed[name][index] = value
        _update(digest, changed)
        return changed

    alternate = _packed(alternate=True)
    _update(digest, alternate)
    for name in inputs.keys() - {"lag"}:
        _exact(alternate[name], inputs[name], "lag edit changed the prefix")
    before, after = _states(net, inputs), _states(net, alternate)
    for a, b in zip(before, after, strict=True):
        _check(a.isfinite().all() and b.isfinite().all(), "nonfinite states")
        for i, t in enumerate(_TIMES):
            _exact(a[i, :t], b[i, :t], "lag changed pre-query state")
    for i, t in enumerate(_TIMES):
        _check(not torch.equal(before[-1][i, t], after[-1][i, t]), "ignored query lag")

    index = (0, 385)
    future = edit(kind=(index, WRITE), key=(index, TIME), value=(index, 42))
    later, _ = net(**future)
    _exact(later[0, :385], full[0, :385], "future token leakage")
    earlier, _ = net(**edit(value=((0, 12), 127)))
    _exact(earlier[0, 100:], full[0, 100:], "previous document leakage")
    _check(later.isfinite().all() and earlier.isfinite().all(), "nonfinite edit")
    if net.variant == "T1":
        changed, _ = net(**edit(value=((1, 511 - 128), 42)))
        _check(changed.isfinite().all(), "nonfinite distant edit")
        return _error(changed[1, 511], full[1, 511], "T1 distant target", 1e-5, 0)


def _gradients(variant, inputs):
    net = ShiftModel(variant).eval()
    logits, _ = net(**inputs)
    labels = torch.full_like(inputs["kind"], -100)
    labels[0, 384], labels[1, 511] = 0, 41
    loss = query_loss(logits, labels)
    _check(logits.isfinite().all() and loss.isfinite(), "gradient forward")
    loss.backward()
    norms = {}
    for i, block in enumerate(net.blocks):
        grad = block.attention.qkv.weight.grad
        _check(grad is not None, "missing projection gradient")
        for name, g in zip("QKV", grad.split((256, 128, 128)), strict=True):
            norms[f"block_{i}/{name}"] = g.norm().item()
    for name, param in net.head.named_parameters():
        _check(param.grad is not None, "missing head gradient")
        norms[f"head/{name}"] = param.grad.norm().item()
    _check(all(math.isfinite(n) and n > 0 for n in norms.values()), "invalid gradient")
    return norms


@torch.inference_mode(False)
@torch.no_grad()
def isolation():
    """Check native equivalence, cache and document semantics, edits and backward paths."""
    with _cpu():
        digest = sha256()
        inputs = _packed()
        _update(digest, inputs)
        results = {}
        for variant in ("T0", "T1"):
            native = ToyModel(variant, "A-T").eval()
            baseline, stored = _audited_forward(native, inputs, shifted=False)
            net = ShiftModel(variant).eval()
            net.load_state_dict(native.state_dict())

            def disable(module, args, kwargs):
                kwargs["query_lag"] = None

            with ExitStack() as stack:
                for block in net.blocks:
                    stack.enter_context(
                        block.attention.register_forward_pre_hook(disable, with_kwargs=True)
                    )
                logits, cache = net(**inputs)
            _exact(logits, baseline, "disabled shift changed native logits")
            _cache_error(cache, stored, exact=True)

            full, saved = _audited_forward(net, inputs, shifted=True)
            for i, t in enumerate(_TIMES):
                _exact(full[i, :t], baseline[i, :t], "off-query shift")
            errors = _parity(net, inputs, full, saved)
            distant = _edits(net, inputs, full, digest)
            if variant == "T1":
                errors["distant_logits"] = distant
            with torch.enable_grad():
                gradients = _gradients(variant, inputs)
            results[variant] = {
                "max_abs_errors": errors,
                "gradient_norms": gradients,
                "native_identical": True,
                "pre_query_identical": True,
                "masks_and_positions_exact": True,
                "future_and_previous_document_isolated": True,
            }
        # Edit only the write exactly at the local boundary.
        positive = _batch([_history(384, "near", (31, 8), (v, 97)) for v in (0, 255)])
        _update(digest, positive)
        logits, _ = _constructed("T1")(**positive)
        _check(logits.isfinite().all(), "lag-31 logits")
        answers = logits[:, 384].argmax(1)
        _exact(answers, torch.tensor([0, 255]), "lag-31 positive control")
        return {**_record(digest), "controls": results, "lag_31_answers": answers.tolist()}
