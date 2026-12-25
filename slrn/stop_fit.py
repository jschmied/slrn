"""One loss intervention. Both model instances are ordinary supplied-routing S."""

from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .c3_fit import learning_rate, optimizer
from .iterations import Iteration
from .iterations_fit import inputs
from .track_b_run import state, sync

ARMS = ("S", "S+")


def penalty(actions):
    stop = actions[0, 6].reshape(4, 4, 4)
    return (stop - torch.eye(4, device=stop.device, dtype=stop.dtype)).square().sum() / 16


def step(model, opt, batch, device, i, arm):
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"] = learning_rate(i, 1250)
    tables = model.tables()
    parts = []
    for k in range(3):
        rows = np.flatnonzero(batch["k"] == k)
        target = torch.as_tensor(batch["target"][rows], device=device, dtype=torch.long)
        snap = model.prepare(*inputs(batch, device, rows), tables)
        parts.append(F.cross_entropy(model.read(snap, k), target, reduction="sum"))
    ce = sum(parts) / 192
    reg = penalty(tables[2])
    total = ce + reg if arm == "S+" else ce
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
    )
    opt.step()
    return torch.stack((ce.detach(), reg.detach(), total.detach(), norm.detach()))


def fit(arm, start, train, plan, save, log):
    device = plan["device"]
    model = Iteration("S", start).to(device)
    save("initial", state(model))
    opt = optimizer(model)
    trace, samples = [], []
    sync(device)
    begin = perf_counter()
    for i, batch in enumerate(train[: plan["updates"]]):
        tick = perf_counter()
        trace.append(step(model, opt, batch, device, i, arm))
        if plan["mode"] != "screen":
            sync(device)
            if i >= 2:
                samples.append(perf_counter() - tick)
        if (i + 1) % 100 == 0 or i + 1 == plan["updates"]:
            log("fit", seed=plan["seed"], arm=arm, step=i + 1, total=trace[-1][2].item())
    sync(device)
    elapsed = perf_counter() - begin
    save("training", {"trace": torch.stack(trace).cpu().numpy()})
    save("final", state(model))
    return {"fit_s": elapsed, "samples": samples, "total": trace[-1][2].item()}
