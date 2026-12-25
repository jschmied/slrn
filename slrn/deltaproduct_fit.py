"""C3 optimizer and disposable synchronized timing for the DeltaProduct comparison."""

from time import perf_counter

import torch
from torch.utils.flop_counter import FlopCounterMode

from data.c3 import LENGTHS, MAIN_CYCLES, WARM, WARM_CYCLES

from . import lanes_fit
from .c3_fit import batch, learning_rate, optimizer, timed, update
from .deltaproduct import ARMS, FIRST, SHAPES, build, readout
from .track_b_run import state, sync


def fit(arm, law, train, plan, save, log):
    if arm not in SHAPES:
        return lanes_fit.fit(arm, law, train, plan, save, log)
    device = plan["device"]
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = build(arm, plan).to(device)
    name = arm + "-" + law
    save(name + "-initial", state(model))
    opt = optimizer(model)
    gates = [model.beta().detach()]
    trace = []
    sync(device)
    start = perf_counter()
    for i, block in enumerate(train, 1):
        opt.param_groups[0]["lr"] = learning_rate(i - 1, len(train))
        trace.append(update(model, opt, *batch(block, law, device)))
        gates.append(model.beta().detach())
        if i % 100 == 0 or i == len(train):
            log("fit", arm=name, step=i, loss=float(trace[-1][0]))
    sync(device)
    elapsed = perf_counter() - start
    stats = torch.stack(trace).cpu().numpy()
    save(name + "-training", {"trace": stats})
    b = torch.stack(gates)
    save(name + "-gates", {"beta": b.cpu().numpy(), "eigen": (1 - b).cpu().numpy()})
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
    if model.kind in SHAPES:
        h = model.states(x, dense[0], "serial")
        calls["terminal"] = lambda: model.head(readout(h, dense[1][x[:, -1]]))
    result = {}
    for k, fn in calls.items():
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            allocated = torch.cuda.memory_allocated()
        result[k + "_s"] = timed(device, fn, repeats)
        if device == "cuda":
            result[k + "_scratch_bytes"] = torch.cuda.max_memory_allocated() - allocated
    return result, outputs


def component_times(model, opt, x, y):
    # First disposable update only. Full-step medians below exclude these barriers.
    device = x.device.type

    def mark():
        sync(device)
        return perf_counter()

    opt.zero_grad(set_to_none=True)
    t0 = mark()
    loss = torch.nn.functional.cross_entropy(model(x), y)
    t1 = mark()
    loss.backward()
    t2 = mark()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
    t3 = mark()
    opt.step()
    t4 = mark()
    return {"forward_s": t1 - t0, "backward_s": t2 - t1, "clip_s": t3 - t2, "optimizer_s": t4 - t3}


def storage(model, opt):
    def size(tensors):
        return sum(t.numel() * t.element_size() for t in tensors)

    return {
        "parameters": size(model.parameters()),
        "gradients": size(p.grad for p in model.parameters()),
        "optimizer": size(
            t for record in opt.state.values() for t in record.values() if torch.is_tensor(t)
        ),
    }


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
        components = component_times(model, opt, x, y)
        with FlopCounterMode(display=False) as counter:
            loss = update(model, opt, x, y)
        trace.append(loss)
        if not torch.isfinite(loss).all():
            raise ValueError("nonfinite probe")
        measurements[str(x.shape[1])] = {
            **components,
            "counted_flops": counter.get_total_flops(),
            "step_s": timed(device, lambda x=x, y=y: update(model, opt, x, y), plan["repeats"]),
        }
    train_peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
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
        "storage_bytes": storage(model, opt),
        "eval": times,
        "peak_bytes": train_peak,
    }


def estimate(probes, plan):
    if set(probes) != set(ARMS):
        raise ValueError("probe arms")
    batches = 36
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
        for r in train.values():
            if not all(
                0 < r[key] < float("inf")
                for key in ("forward_s", "backward_s", "clip_s", "optimizer_s")
            ):
                raise ValueError("component timing")
        names = {"table", "tree_table", "serial", "tree", "prefix", "head"}
        if arm in SHAPES:
            names.add("terminal")
        for r in times.values():
            required = {k + "_s" for k in names}
            if plan["device"] == "cuda":
                required.update(k + "_scratch_bytes" for k in names)
            if (
                set(r) != required
                or not all(0 < r[k + "_s"] < float("inf") for k in names)
                or min(r.values()) < 0
            ):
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
        if arm in SHAPES:
            m, d, f = SHAPES[arm]
            detail[arm]["affine_by_length"] = {}
            for n in plan["lengths"]:
                # Number of batched combine invocations and per-word head compositions.
                levels = (n - 1).bit_length()
                detail[arm]["affine_by_length"][str(n)] = {
                    "table_calls": f - 1,
                    "table_compositions": 6 * m * (f - 1),
                    "tree_calls": levels,
                    "tree_compositions": m * (n - 1),
                    "prefix_calls": levels,
                    "prefix_compositions": m * sum(n - 2**i for i in range(levels)),
                    "serial_gather_bytes": 4 * m * (n * f * (4 + d) + 3),
                    "dense_gather_bytes": 4 * m * (n * 3 * (3 + d) + 3),
                }
    full = 2 * sum(r["fit_s"] + r["eval_s"] for r in detail.values())
    return {
        "per_arm": detail,
        "batches_per_length": batches,
        "four_fit_train_s": 2 * sum(detail[a]["fit_s"] for a in FIRST),
        "twelve_fit_eval_s": full,
        "two_expanded_cells_s": 2 * full,
    }
