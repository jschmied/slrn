"""One fixed trajectory per arm/law, plus separate disposable timing probes."""

from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from data.c3 import LENGTHS
from eval.c3 import resources

from .c3 import build
from .track_b_run import state, sync


def batch(data, law, device):
    return tuple(torch.as_tensor(data[k], dtype=torch.long, device=device) for k in ("x", law))


def optimizer(model):
    return torch.optim.AdamW(
        model.parameters(), lr=0.003, weight_decay=0.0, foreach=False, fused=False
    )


def update(model, opt, x, y):
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
    opt.step()
    return torch.stack([loss.detach(), norm.detach()])


def reload(arm, initial, weights, device):
    model = build(arm, initial)
    model.load_state_dict({k: torch.from_numpy(a) for k, a in weights.items()}, strict=True)
    return model.to(device).eval().requires_grad_(False)


def fit(arm, law, train, plan, save, log, limited):
    device = plan["device"]
    seed = plan["seed"] + 1
    model = build(arm, seed).to(device)
    name = arm + "-" + law
    save(name + "-initial", state(model))
    opt = optimizer(model)
    trace = []
    sync(device)
    start = perf_counter()
    for i, block in enumerate(train, 1):
        trace.append(update(model, opt, *batch(block, law, device)))
        if i % 100 == 0 or i == len(train):
            log("fit", arm=name, step=i, loss=float(trace[-1][0]))
        if arm == "Tiny" and i == limited * len(LENGTHS):
            save(name + "-budget", state(model))
    sync(device)
    elapsed = perf_counter() - start
    stats = torch.stack(trace).cpu().numpy()
    save(name + "-training", {"trace": stats})
    save(name + "-final", state(model))
    return {"fit_s": elapsed, "loss": float(stats[-1, 0]), "scale": getattr(model, "scale", None)}


@torch.no_grad()
def predict(model, panels, device):
    out = {}
    for n, panel in panels.items():
        x = torch.as_tensor(panel["x"], dtype=torch.long, device=device)
        out[str(n)] = torch.cat([model(piece) for piece in x.split(192)]).cpu().numpy()
    return out


def overfit(plan, panels, save):
    # One example per class per length, from the disposable diagnostic stream.
    device = plan["device"]
    model = build("Tiny", plan["seed"] + 1).to(device)
    opt = optimizer(model)
    blocks = []
    for n in LENGTHS:
        x, y = batch(panels[n], "Z8", device)
        idx = torch.as_tensor(
            [int(np.flatnonzero(panels[n]["Z8"] == i)[0]) for i in range(8)], device=device
        )
        blocks.append((x[idx], y[idx]))
    trace = []
    for i in range(plan["overfit"]):
        trace.append(update(model, opt, *blocks[i % len(blocks)]))
    with torch.no_grad():
        logits = torch.stack([model(x) for x, _ in blocks]).cpu().numpy()
    save("tiny-overfit", {"logits": logits, "trace": torch.stack(trace).cpu().numpy()})
    save("tiny-overfit-final", state(model))


def timed(device, fn, repeats):
    fn()
    samples = []
    for _ in range(repeats):
        sync(device)
        start = perf_counter()
        fn()
        sync(device)
        samples.append(perf_counter() - start)
    return median(samples)


@torch.no_grad()
def latency(model, arm, x, repeats):
    device = x.device.type
    cost = resources(arm, x.shape[1])
    if arm == "Tiny":
        return {"cost": cost, "forward_s": timed(device, lambda: model(x), repeats)}

    def run(tree):
        ops = model.transitions(tree)

        def apply():
            return model(x, operators=ops, tree=tree)

        return (
            apply(),
            timed(device, apply, repeats),
            timed(device, lambda: model.transitions(tree), repeats),
        )

    a, serial, setup = run(False)
    b, tree, compact_setup = run(True)
    ops = model.transitions(True)
    c = model.scan(x, ops)
    prefix = timed(device, lambda: model.scan(x, ops), repeats)
    torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(a, c, rtol=1e-3, atol=1e-3)
    return {
        "cost": cost,
        "serial_s": serial,
        "tree_s": tree,
        "prefix_s": prefix,
        "prefix_max_logit_delta": float((a - c).abs().max()),
        "table_s": setup,
        "tree_table_s": compact_setup,
        "max_logit_delta": float((a - b).abs().max()),
    }


def probe_arm(arm, plan, train, test, save):
    device = plan["device"]
    model = build(arm, plan["seed"] + 1).to(device)
    opt = optimizer(model)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    measurements = {}
    for data in train[: len(LENGTHS)]:
        x, y = batch(data, "Z8", device)
        # Exclude first-use optimizer allocation. This counter covers supported
        # operations only. Never infer total hardware FLOPs from this value.
        update(model, opt, x, y)
        with FlopCounterMode(display=False) as counter:
            loss = update(model, opt, x, y)
        if not torch.isfinite(loss).all():
            raise ValueError("nonfinite probe")
        measurements[str(x.shape[1])] = {
            "counted_flops": counter.get_total_flops(),
            "step_s": timed(device, lambda x=x, y=y: update(model, opt, x, y), plan["repeats"]),
        }
    model.eval()
    times = {}
    raw = {}
    for n in plan["lengths"]:
        x, _ = batch(test[n], "Z8", device)
        x = x[:192]
        times[str(n)] = latency(model, arm, x, plan["repeats"])
        with torch.no_grad():
            raw[str(n)] = model(x).cpu().numpy()
    save(arm + "-probe-final", state(model))
    save(arm + "-probe", raw)
    return {
        "train": measurements,
        "eval": times,
        "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
    }


def estimate(probes):
    def total(arm, key):
        return sum(m[key] for m in probes[arm]["train"].values())

    q = total("Q", "counted_flops")
    tiny = total("Tiny", "counted_flops")
    limited = int(100 * q // tiny)
    if not 0 < limited < 100:
        raise ValueError("check counted operation coverage")

    def seconds(arm):
        times = probes[arm]["eval"]
        # Each panel has 6144 words = 32 batches of 192.
        return 2 * (
            100 * total(arm, "step_s")
            + 32
            * sum(
                (v["forward_s"] if arm == "Tiny" else v["serial_s"] + v["table_s"])
                for v in times.values()
            )
        )

    costs = {a: seconds(a) for a in probes}
    return {
        "proxy_cycles": limited,
        "proxy_ratio": limited * tiny / (100 * q),
        "four_fit_train_s": 200 * sum(total(a, "step_s") for a in ("Q", "C")),
        "ten_fit_plus_two_eval_s": sum(costs.values())
        + costs["Tiny"]
        - 200 * total("Tiny", "step_s"),
    }


@torch.no_grad()
def mechanism(model, book, panel):
    """CPU FP64 diagnostics on at most 64 held-out words, outside primary scores."""
    x = torch.from_numpy(panel["x"][:64].astype(np.int64))
    direct = model.endpoint(x)
    model = model.double()
    ops = model.transitions()[torch.as_tensor(book["tokens"])]
    eye = torch.eye(4, dtype=torch.float64)
    inverse = (ops[::2] @ ops[1::2] - eye).square().mean().sqrt()
    products = ops[:, None] @ ops[None, :]
    commutator = products - products.transpose(0, 1)
    orbit = (commutator @ model.start[..., None]).square().mean().sqrt()
    accurate = model.endpoint(x)
    inserted = torch.tensor(book["tokens"][:2]).expand(len(x), -1)
    extended = model.endpoint(torch.cat([inserted, x], 1))
    return {
        "inverse_rms": float(inverse),
        "commutator_start_rms": float(orbit),
        "max_norm_drift": float((direct.norm(dim=1) - 1).abs().max()),
        "max_fp64_error": float((direct - accurate).abs().max()),
        "inverse_prefix_rms": float((accurate - extended).square().mean().sqrt()),
    }
