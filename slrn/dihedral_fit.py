"""Fit and time the frozen curriculum without changing the historical C3 runner."""

from time import perf_counter

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from data.c3 import LENGTHS, MAIN_CYCLES, WARM, WARM_CYCLES

from .c3_fit import batch, learning_rate, optimizer, timed, update
from .c3_fit import latency as c3_latency
from .dihedral import ARMS, MATCHED, build, parameters
from .track_b_run import state, sync


def reload(arm, initial, weights, device):
    model = build(arm, initial, weights["head.weight"].shape[0])
    model.load_state_dict({k: torch.from_numpy(a) for k, a in weights.items()}, strict=True)
    return model.to(device).eval().requires_grad_(False)


def fit(arm, law, train, plan, save, log, limited):
    device = plan["device"]
    seed = plan["seed"] + 1
    model = build(arm, seed, plan["classes"]).to(device)
    name = arm + "-" + law
    save(name + "-initial", state(model))
    opt = optimizer(model)
    trace = []
    sync(device)
    start = perf_counter()
    for i, block in enumerate(train, 1):
        opt.param_groups[0]["lr"] = learning_rate(i - 1, len(train))
        trace.append(update(model, opt, *batch(block, law, device)))
        if i % 100 == 0 or i == len(train):
            log("fit", arm=name, step=i, loss=float(trace[-1][0]))
        if arm == "Tiny" and i == len(WARM) * plan["warm_cycles"] + limited * len(LENGTHS):
            save(name + "-budget", state(model))
    sync(device)
    elapsed = perf_counter() - start
    stats = torch.stack(trace).cpu().numpy()
    save(name + "-training", {"trace": stats})
    save(name + "-final", state(model))
    return {"fit_s": elapsed, "loss": float(stats[-1, 0]), "scale": getattr(model, "scale", None)}


def overfit(plan, panels, save):
    # One example per class per length, from the disposable diagnostic stream.
    device = plan["device"]
    model = build("Tiny", plan["seed"] + 1, plan["classes"]).to(device)
    opt = optimizer(model)
    blocks = []
    for n in LENGTHS:
        x, y = batch(panels[n], "cyclic", device)
        idx = torch.as_tensor(
            [int(np.flatnonzero(panels[n]["cyclic"] == i)[0]) for i in range(plan["classes"])],
            device=device,
        )
        blocks.append((x[idx], y[idx]))
    trace = []
    for i in range(plan["overfit"]):
        trace.append(update(model, opt, *blocks[i % len(blocks)]))
    with torch.no_grad():
        logits = torch.stack([model(x) for x, _ in blocks]).cpu().numpy()
    save("tiny-overfit", {"logits": logits, "trace": torch.stack(trace).cpu().numpy()})
    save("tiny-overfit-final", state(model))


def latency(model, arm, x, repeats):
    # Timings use the actual model. Correct C3's eight-class MAC accounting.
    result = c3_latency(model, "SO4x4" if arm == MATCHED else arm, x, repeats)
    cost = result["cost"]
    k = model.head.out_features
    cost["parameters"] = parameters(arm, k)
    if arm == "Tiny":
        for key in ("useful_mac", "dense_mac"):
            cost[key] += 4 * (k - 8)
    else:
        cost["head_mac"] = 4 * k * model.lanes
        cost["serial_mac"] += 4 * (k - 8) * model.lanes
    return result


def probe_arm(arm, plan, train, test, save):
    device = plan["device"]
    model = build(arm, plan["seed"] + 1, plan["classes"]).to(device)
    opt = optimizer(model)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    measurements = {}
    start = plan["warm_cycles"] * len(WARM)
    blocks = train[: len(WARM)] + train[start : start + len(LENGTHS)]
    for i, data in enumerate(blocks):
        opt.param_groups[0]["lr"] = learning_rate(i, len(blocks))
        x, y = batch(data, "cyclic", device)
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
        x, _ = batch(test[n], "cyclic", device)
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
    if set(probes) != set(ARMS):
        raise ValueError("probe arms")
    for record in probes.values():
        if set(record["train"]) != set(map(str, WARM + LENGTHS)):
            raise ValueError("probe train lengths")
        for update_cost in record["train"].values():
            if not (update_cost["counted_flops"] > 0 and update_cost["step_s"] > 0):
                raise ValueError("probe measurements")

    def cycle(arm, lengths, key):
        return sum(probes[arm]["train"][str(n)][key] for n in lengths)

    def total(arm, key):
        return WARM_CYCLES * cycle(arm, WARM, key) + MAIN_CYCLES * cycle(arm, LENGTHS, key)

    key = "counted_flops"
    q = total("Q", key)
    warm = WARM_CYCLES * cycle("Tiny", WARM, key)
    main = cycle("Tiny", LENGTHS, key)
    limited = int((q - warm) // main)
    if not 0 < limited < MAIN_CYCLES:
        raise ValueError("check counted operation coverage")

    def evaluation(arm):
        # Each panel has 6912 words = 36 batches of 192.
        return 36 * sum(
            (v["forward_s"] if arm == "Tiny" else v["serial_s"] + v["table_s"])
            for v in probes[arm]["eval"].values()
        )

    return {
        "proxy_cycles": limited,
        "proxy_step": WARM_CYCLES * len(WARM) + limited * len(LENGTHS),
        "proxy_ratio": (warm + limited * main) / q,
        "four_fit_train_s": 2 * sum(total(a, "step_s") for a in ("Q", "C")),
        "twelve_fit_fourteen_eval_s": 2
        * (sum(total(a, "step_s") + evaluation(a) for a in probes) + evaluation("Tiny")),
    }
