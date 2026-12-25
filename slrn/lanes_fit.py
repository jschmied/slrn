"""C3 optimizer and disposable synchronized timing for the lane comparison."""

from time import perf_counter

import torch
from torch.utils.flop_counter import FlopCounterMode

from data.c3 import LENGTHS, MAIN_CYCLES, WARM, WARM_CYCLES

from .c3_fit import batch, learning_rate, optimizer, timed, update
from .lanes import ARMS, FIRST, build
from .track_b_run import state, sync


def fit(arm, law, train, plan, save, log):
    device = plan["device"]
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = build(arm, plan).to(device)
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
    sync(device)
    elapsed = perf_counter() - start
    stats = torch.stack(trace).cpu().numpy()
    save(name + "-training", {"trace": stats})
    save(name + "-final", state(model))
    return {
        "fit_s": elapsed,
        "loss": float(stats[-1, 0]),
        "scale": model.scale,
        "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
    }


@torch.no_grad()
def latency(model, x, repeats):
    device = x.device.type
    dense = model.transitions()
    compact = model.transitions(True)
    endpoint = model.endpoint(x, operators=dense)

    def serial():
        return model(x, operators=dense)

    def tree():
        return model(x, operators=compact, tree=True)

    def prefix():
        return model.scan(x, compact)

    outputs = {"serial": serial(), "tree": tree(), "prefix": prefix()}
    for value in outputs.values():
        torch.testing.assert_close(outputs["serial"], value, rtol=1e-3, atol=1e-3)
    calls = {
        "serial": serial,
        "tree": tree,
        "prefix": prefix,
        "table": model.transitions,
        "tree_table": lambda: model.transitions(True),
        "head": lambda: model.head(endpoint),
    }
    return {k + "_s": timed(device, fn, repeats) for k, fn in calls.items()}, outputs


def probe_arm(arm, plan, train, test, save):
    device = plan["device"]
    model = build(arm, plan).to(device)
    save(arm + "-probe-initial", state(model))
    opt = optimizer(model)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    measurements = {}
    trace = []
    start = plan["warm_cycles"] * len(WARM)
    blocks = train[: len(WARM)] + train[start : start + len(LENGTHS)]
    for i, data in enumerate(blocks):
        opt.param_groups[0]["lr"] = learning_rate(i, len(blocks))
        x, y = batch(data, plan["laws"][1], device)
        # Exclude first-use optimizer allocation. This counter covers supported
        # operations only. Never infer total hardware FLOPs from this value.
        update(model, opt, x, y)
        with FlopCounterMode(display=False) as counter:
            loss = update(model, opt, x, y)
        trace.append(loss)
        if not torch.isfinite(loss).all():
            raise ValueError("nonfinite probe")
        measurements[str(x.shape[1])] = {
            "counted_flops": counter.get_total_flops(),
            "step_s": timed(device, lambda x=x, y=y: update(model, opt, x, y), plan["repeats"]),
        }
    model.eval()
    times = {}
    raw = {}
    save(arm + "-probe-training", {"trace": torch.stack(trace).cpu().numpy()})
    for n in plan["lengths"]:
        x, _ = batch(test[n], plan["laws"][1], device)
        x = x[:192]
        times[str(n)], outputs = latency(model, x, plan["repeats"])
        for key, z in outputs.items():
            raw[f"{n}-{key}"] = z.cpu().numpy()
    save(arm + "-probe-final", state(model))
    save(arm + "-probe", raw)
    return {
        "train": measurements,
        "eval": times,
        "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
    }


def estimate(probes, plan):
    if set(probes) != set(ARMS):
        raise ValueError("probe arms")
    batches = 32 if plan["task"] == "Q8" else 36
    detail = {}
    for arm, record in probes.items():
        train = record["train"]
        times = record["eval"]
        if set(train) != set(map(str, WARM + LENGTHS)) or set(times) != set(
            map(str, plan["lengths"])
        ):
            raise ValueError("probe lengths")
        if plan["device"] == "cuda" and not record["peak_bytes"] > 0:
            raise ValueError("probe peak")
        for r in train.values():
            if not (0 < r["counted_flops"] < float("inf") and 0 < r["step_s"] < float("inf")):
                raise ValueError("probe update")
        for r in times.values():
            if set(r) != {
                "table_s",
                "tree_table_s",
                "serial_s",
                "tree_s",
                "prefix_s",
                "head_s",
            } or not all(0 < t < float("inf") for t in r.values()):
                raise ValueError("probe timing")

        def budget(key, train=train):
            return sum(
                train[str(n)][key] * (WARM_CYCLES if n in WARM else MAIN_CYCLES)
                for n in WARM + LENGTHS
            )

        detail[arm] = {
            "fit_s": budget("step_s"),
            "counted_flops": budget("counted_flops"),
            "eval_s": batches * sum(r["serial_s"] + r["table_s"] for r in times.values()),
        }
    full = 2 * sum(r["fit_s"] + r["eval_s"] for r in detail.values())
    return {
        "per_arm": detail,
        "batches_per_length": batches,
        "four_fit_train_s": 2 * sum(detail[a]["fit_s"] for a in FIRST),
        "twelve_fit_eval_s": full,
        "two_expanded_cells_s": 2 * full,
    }
