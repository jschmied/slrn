"""Isolated SO4x3 comparisons on the PR125 public stream and original panels."""

from time import perf_counter

import numpy as np
import torch

from data.selective import streams
from eval.selective import gates, metrics

from .c3_fit import learning_rate, optimizer
from .e1_run import digest, dump
from .selective_fit import predict, step
from .selective_run import manifest, pin, protocol
from .track_b_run import state, sync


def records(out, rep, device, variant):
    plan = protocol("screen" if rep else "smoke", rep)
    plan.update(
        device=device,
        source=pin(),
        variant=variant.config(),
        exploratory=True,
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "plan.json", plan)
    data = streams(plan)
    dump(out / "streams.json", manifest(data))
    _, train, diag, final = data
    rows = {}
    fits = {}
    for law in ("group", "cyclic"):
        model = variant.record(plan["seed"] + 1).to(device)
        np.savez(out / f"{law}-initial.npz", **state(model))
        opt = optimizer(model)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        sync(device)
        start = perf_counter()
        trace = []
        for i, batch in enumerate(train):
            opt.param_groups[0]["lr"] = learning_rate(i, len(train))
            trace.append(step(model, opt, batch, law, device))
        sync(device)
        fits[law] = {
            "train_s": perf_counter() - start,
            "params": sum(p.numel() for p in model.parameters()),
            "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
            "scale": model.scale,
        }
        np.savez(out / f"{law}-final.npz", **state(model))
        np.savez(out / f"{law}-train.npz", trace=torch.stack(trace).cpu().numpy())
        model.eval()
        for split, panels in (("diag", diag), ("final", final)):
            z = predict(model, panels, plan, diag=True)
            np.savez(out / f"{law}-{split}-logits.npz", **z)
            if split == "diag":
                continue
            rows[law] = {}
            obs = {}
            for name, p in panels.items():
                row, hits = metrics(p, law, z[name], bool((p["site"] >= 0).all()))
                rows[law][name] = row
                obs[name + ".hits"] = hits
                for field, a in variant.observe_records(model, p, device).items():
                    obs[name + "." + field] = a
            np.savez_compressed(out / f"{law}-obs.npz", **obs)
    if plan["source"] != pin() or plan["variant"] != variant.config():
        raise ValueError("source changed")
    result = {
        "fits": fits,
        "rows": rows,
        "checks": gates(**rows),
        "files": {f.name: digest(f) for f in out.iterdir()},
    }
    dump(out / "report.json", result)
    return result["checks"]
