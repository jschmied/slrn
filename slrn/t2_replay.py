"""One GB10 correctness-lane job. Replay the pinned I-035d T2 arrays without sampling."""

import argparse
import hashlib
import json
import math
import resource
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import frozen_study as fs
from . import i035d as d
from . import orth_validation as val
from . import t2_inference as engine


def archived(signature, cpu):
    raw = engine.ARCHIVE.read_bytes()
    fs.check(hashlib.sha256(raw).hexdigest() == engine.DIGEST, "I-035d archive digest")
    r = json.loads(raw)
    fs.check(
        r["study"] == "I-035d"
        and r["phase"] == "accuracy"
        and r["mode"] == "formal"
        and r["seed"] == d.FORMAL_SEED
        and r["complete"]
        and r["passed"],
        "archive status",
    )
    old = r["identity"]
    if not cpu:
        for key in ("torch", "cuda", "python", "numpy", "hardware", "device"):
            fs.check(old[key] == signature[key], "runtime mismatch " + key)
    for k, value in signature["pins"].items():
        if k not in ("inference", "replay"):
            fs.check(old["pins"][k] == value, "I-035d pin mismatch " + k)
    data = d.decode(r["panels"][val.T2])
    fs.check(data["s"].shape == (512, 4) and np.isfinite(data["s"]).all(), "starts")
    for work in d.WORK:
        x = data[work]
        fs.check(x.shape == (512, 512 if work == "fresh" else 256, 3), "action shape")
        val.valid(val.T2, x)
    return data


def separation(model, h, anti, initial):
    dist = (h - anti).norm(dim=1)
    a, c = model.decode_state(h), model.decode_state(anti)
    cosine = (a * c).sum(1) / (a.norm(dim=1) * c.norm(dim=1)).clamp_min(1e-12)
    return {
        "min_initial": float(initial.min()),
        "min_final": float(dist.min()),
        "max_separation_drift": float((initial - dist).abs().max()),
        "max_antipode_cos": float(cosine.max()),
        "collapsed": int((dist < 1e-7).sum()),
    }


@torch.inference_mode()
def audit(model, device, starts, actions, truth, batch, work):
    n = len(starts) if batch == 128 else batch
    fs.check(n % batch == 0 and actions.shape[1] >= 256, "incomplete replay")
    path = engine._Structured(model, device)
    maxima = {}
    pairs = {}
    decoded = {depth: [] for depth in engine.DEPTHS}

    def track(key, x):
        err = x.abs().amax()
        maxima[key] = torch.maximum(maxima[key], err) if key in maxima else err

    for i in range(0, n, batch):
        s = torch.as_tensor(starts[i : i + batch], device=device, dtype=torch.float32)
        ops = torch.as_tensor(actions[i : i + batch, :256], device=device, dtype=torch.float32)
        h = z = model.encode_init(s)
        twins = i == 0 and work == "fresh"
        if twins:
            hn = zn = model.encode_init(-s)
            initial = (h - hn).norm(dim=1)
        for depth, x in enumerate(ops.unbind(1), 1):
            a = d.assemble(model, model.op_enc(x))
            q = torch.linalg.matrix_exp(a)
            mat = path.matrix(x)
            nxt = model.step_state(h, x)
            track("instrument", nxt - path.apply(q, h))
            track("skew", a + a.mT)
            track("structured_gap", q - mat)
            track("structured_orth", mat.mT @ mat - path.eye)
            h, z = nxt, path.apply(mat, z)
            if twins and depth <= 64:
                hn, zn = path.apply(q, hn), path.apply(mat, zn)
                if depth == 64:
                    pairs = {
                        "native": separation(model, h, hn, initial),
                        "structured": separation(model, z, zn, initial),
                    }
            if depth in decoded:
                decoded[depth].append(torch.stack((model.decode_state(h), model.decode_state(z))))
    stats = {key: float(v) for key, v in maxima.items()}
    fs.check(all(map(math.isfinite, stats.values())), "nonfinite operator")
    metrics = {}
    for depth, parts in decoded.items():
        native, candidate = torch.cat(parts, dim=1).double().cpu().numpy()
        metrics[str(depth)] = d.gate(val.T2, truth[depth, :n], native, candidate, "structured")
    cell = {"paths": n, "maxima": stats, "distinguishability": pairs, "metrics": metrics}
    cell["passed"] = engine.cell_pass(cell, batch, work)
    return cell


def replay(report, out, cpu, smoke):
    device = d.setup(smoke, cpu)
    if cpu and not d.o.LEDGER.exists():
        models = {"planted": d.o.exact_t2()}
        pins = {}
    else:
        all_models, pins = val.pinned([val.T2])
        models = all_models[val.T2]
        fs.check(set(models) == set(d.o.FIT_SEEDS), "eight checkpoints required")
    signature = engine.identity(pins, device)
    data = archived(signature, cpu)
    report.update(
        identity=signature,
        controls=d.controls(device),
        controls_passed=True,
        input_sha256={k: fs.digest(data[k]) for k in ("s", *d.WORK)},
    )
    fs.save(out, report)
    batches = (1, 16) if smoke else engine.BATCHES
    n = max(batches) if smoke else 512
    truth = {k: val.truth(val.T2, data["s"][:n], data[k][:n, :256]) for k in d.WORK}
    start = time.monotonic()
    for sd, m in models.items():
        m.eval().to(device)
        for b in batches:
            for work in d.WORK:
                cell = audit(m, device, data["s"], data[work], truth[work], b, work)
                report["cells"][f"{val.T2}/{sd}/{b}/{work}"] = cell
        m.cpu()
        fs.save(out, report)
        print(
            "checkpoint",
            sd,
            "cells",
            len(report["cells"]),
            "seconds",
            time.monotonic() - start,
            flush=True,
        )
        if smoke:
            break
    report["passed"] = (
        len(report["cells"]) == 10 and all(c["passed"] for c in report["cells"].values())
        if smoke
        else engine.grid_pass(report["cells"])
    )
    if not cpu:
        report["peak_device_bytes"] = torch.cuda.max_memory_reserved()
    report["complete"] = True


def run(out, dispatcher_id="", remaining_seconds=600.0, smoke=False, cpu_smoke=False):
    fs.check(not cpu_smoke or smoke, "CPU is smoke only")
    fs.check(cpu_smoke or dispatcher_id.strip(), "GPU dispatcher ID required")
    fs.check(math.isfinite(remaining_seconds) and remaining_seconds > 15, "invalid dispatcher time")
    limit = min(600.0, remaining_seconds) - 10
    start = time.monotonic()
    report = {
        "schema": engine.SCHEMA,
        "mode": "smoke" if smoke else "formal",
        "dispatcher": dispatcher_id.strip(),
        "limit_s": limit,
        "accuracy_sha256": engine.DIGEST,
        "draws": 0,
        "complete": False,
        "passed": False,
        "cells": {},
    }

    def stop(*_):
        raise TimeoutError("dispatcher termination or deadline")

    out.touch(exist_ok=False)
    fs.save(out, report)
    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGALRM, signal.SIGTERM)}
    signal.setitimer(signal.ITIMER_REAL, limit)
    try:
        replay(report, out, cpu_smoke, smoke)
    except BaseException as exc:
        report.update(abort=repr(exc), passed=False, complete=False)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        report.update(
            seconds=time.monotonic() - start,
            peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
        )
        fs.save(out, report)
    fs.check(report["passed"], "replay failed, retain native")
    print(report["mode"], "passed", len(report["cells"]), "cells", out, "sha256", fs.sha(out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dispatcher-id", default="")
    parser.add_argument("--remaining-seconds", type=float, default=600.0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu-smoke", action="store_true")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
