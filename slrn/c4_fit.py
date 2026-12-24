"""C4 fits, checkpoint inference and the isolated GB10 timing grid."""

from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from data.c4 import FINAL, LOADS, MAIN, PUBLIC, WARM

from .c3_fit import learning_rate, optimizer
from .c4 import ARMS, PARAMS, Bank
from .track_b_run import state, sync


def inputs(data, device, start=0, end=None):
    return [torch.as_tensor(data[k][start:end], dtype=torch.long, device=device) for k in PUBLIC]


def step(model, opt, data, law, device, profile=False):
    opt.zero_grad(set_to_none=True)
    y = torch.as_tensor(data[law], dtype=torch.long, device=device)
    pred = model(*inputs(data, device))
    loss = F.cross_entropy(pred.flatten(0, 1), y.flatten())
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
    )
    if profile:
        sync(device)
        start = perf_counter()
    opt.step()
    if profile:
        sync(device)
        return perf_counter() - start
    return torch.stack((loss.detach(), norm.detach()))


def fit(arm, law, train, plan, save, log):
    device = plan["device"]
    name = f"{arm}-{law}"
    model = Bank(arm, plan["seed"] + 1).to(device)
    save(name + "-initial", state(model))
    opt = optimizer(model)
    trace = []
    sync(device)
    start = perf_counter()
    for i, data in enumerate(train):
        opt.param_groups[0]["lr"] = learning_rate(i, len(train))
        trace.append(step(model, opt, data, law, device))
        if (i + 1) % 100 == 0 or i + 1 == len(train):
            log("fit", name=name, step=i + 1, loss=trace[-1][0].item())
    sync(device)
    elapsed = perf_counter() - start
    history = torch.stack(trace).cpu().numpy()
    save(name + "-training", {"trace": history})
    save(name + "-final", state(model))
    return {"fit_s": elapsed, "loss": float(history[-1, 0]), "scale": model.scale}


def restore(arm, plan, weights):
    m = Bank(arm, plan["seed"] + 1)
    m.load_state_dict({k: torch.from_numpy(a) for k, a in weights.items()}, strict=True)
    return m.to(plan["device"]).eval().requires_grad_(False)


@torch.no_grad()
def predict(model, panels, plan, *, diagnostic=False):
    out = {}
    batch = plan["batch"]
    for k, data in panels.items():
        parts = []
        for i in range(0, len(data["keys"]), batch):
            x = inputs(data, plan["device"], i, i + batch)
            result = [model(*x)]
            if not diagnostic:
                result.extend(model.diagnostics(*x))
            parts.append(torch.stack(result).cpu().numpy())
        joined = np.concatenate(parts, axis=1)
        if diagnostic:
            out[k] = joined[0]
        else:
            for tag, a in zip(("learned", "forced", "static", "zero"), joined, strict=True):
                out[k + "." + tag] = a
    return out


def resources(arm, n, length, batch):
    d = 12 if arm == "SO4x3" else 16
    p = PARAMS[arm]
    return {
        "parameters": p,
        "bank_bytes": 32 * d * 4,
        "address_table_bytes": 24 * 32 * 4,
        "address_bytes": n * 32 * 4,
        "read_bytes": n * d * 4,
        "logit_bytes": n * 8 * 4,
        "transition_table_bytes": 6 * d * 4 * 4,
        "optimizer_moment_bytes": 8 * p,
        "batch": batch,
        "op_mac": 32 * d * 4,
        "history_op_mac": length * 32 * d * 4,
        "address_table_mac": 24 * 32 * 32,
        "head_mac": n * d * 8,
        "read_mac": n * d * 32,
        "rank_one_mult": n * 32 * d,
        "write_mask_mac": (length + 1) * n * 32 * d,
        "write_scratch_bytes": n * 32 * d * 4,
        "mask_bytes": (length + 1) * n * 4,
        "gathered_op_bytes": length * d * 4 * 4,
    }


def timing(fn, device):
    sync(device)
    start = perf_counter()
    result = fn()
    sync(device)
    return perf_counter() - start, result


def probe(arm, plan, train, panels):
    device = plan["device"]
    model = Bank(arm, plan["seed"] + 1).to(device)
    opt = optimizer(model)
    results = {}
    for is_update, blocks in ((True, train), (False, panels.values())):
        for data in blocks:
            b, n = data["keys"].shape
            length = data["ops"].shape[1]
            tag = "update" if is_update else "forward"
            name = f"{tag}-{n}-{length}"
            if name in results or b != plan["batch"]:
                raise ValueError("probe shape")
            samples = []
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()

            def update(data=data):
                return step(model, opt, data, "group", device, profile=True)

            @torch.no_grad()
            def forward(data=data):
                x = inputs(data, device)
                logits = model(*x)
                return torch.stack((logits, *model.diagnostics(*x))).cpu().numpy()

            for rep in range(plan["repeats"] + 1):
                seconds, value = timing(update if is_update else forward, device)
                if not np.isfinite(value).all():
                    raise ValueError("nonfinite probe")
                with torch.no_grad():
                    table_s, table = timing(model.transitions, device)
                    if not torch.isfinite(table).all():
                        raise ValueError("invalid table")
                if rep:
                    samples.append([seconds, table_s, *([value] if is_update else [])])
            results[name] = {
                "samples": samples,
                "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
            }
    return results


def project(records, plan):
    """Project full screens even when the disposable probe uses a short schedule."""
    if set(records) != set(ARMS):
        raise ValueError("probe arms")
    projection = {}
    for arm, grid in records.items():
        shapes = {f"update-1-{l}": 100 for l in WARM}
        # Each main cycle visits each load/length combination once.
        shapes.update({f"update-{n}-{l}": 50 for n in LOADS for l in MAIN})
        for n in LOADS:
            for l in (0, *FINAL):
                # Each panel gets its own last partial batch.
                shapes[f"forward-{n}-{l}"] = 28 if l else (1 if n == 1 else 6)
        if set(grid) != set(shapes):
            raise ValueError("incomplete timing grid")
        summary = {}
        train_s = eval_s = diag_s = 0.0
        for key, reps in shapes.items():
            tag, n, l = key.split("-")
            record = grid[key]
            samples = np.array(record["samples"], dtype=float)
            peak = record["peak_bytes"]
            if plan["device"] == "cuda" and (type(peak) is not int or peak <= 0):
                raise ValueError("peak allocation")
            if (
                samples.shape != (plan["repeats"], 3 if tag == "update" else 2)
                or not np.isfinite(samples).all()
                or (samples <= 0).any()
            ):
                raise ValueError("probe measurements")
            med = np.median(samples, axis=0)
            summary[key] = {
                "median": med.tolist(),
                "mad": np.median(abs(samples - med), axis=0).tolist(),
                "resources": resources(arm, int(n), int(l), plan["batch"]),
            }
            if tag == "update":
                train_s += float(med[0]) * reps
            else:
                eval_s += float(med[0]) * reps
                if arm == "C" and (l in ("8", "32") or (n, l) == ("4", "0")):
                    diag_s += float(med[0]) * 2
        projection[arm] = {
            "two_fit_s": 2 * train_s,
            "two_final_s": 2 * eval_s,
            "diagnostic_proxy_s": diag_s,
            "grid": summary,
        }
    return {
        "arms": projection,
        "eight_fit_s": sum(r["two_fit_s"] for r in projection.values()),
        "eight_final_s": sum(r["two_final_s"] for r in projection.values()),
        "diagnostic_proxy_s": sum(r["diagnostic_proxy_s"] for r in projection.values()),
    }
