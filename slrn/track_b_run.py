"""Private stage-1 runner and offline verification. See docs/track-b-stage1.md."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from data.track_b import audit_splits, generate, labels
from eval.track_b import recount, replay, tensors

from .track_b import ARMS, Reader

SOURCES = (
    "data/track_b.py",
    "eval/track_b.py",
    "slrn/track_b.py",
    "slrn/track_b_run.py",
    "slrn/matrix_state.py",
    "slrn/filters.py",
    "docs/track-b-stage1.md",
)


REPLICATIONS = {1: 508300, 2: 508400}


def protocol(mode, replication=None):
    # Independent namespaces for disposable probes, tests and the registered pair.
    start, steps, batch, count, device = {
        "smoke": (508000, 4, 8, 64, "cpu"),
        "probe": (508100, 32, 64, 256, "cuda"),
        "screen": (508200, 1024, 64, 4096, "cuda"),
    }[mode]
    if replication is not None:
        if mode != "screen" or type(replication) is not int or replication not in REPLICATIONS:
            raise ValueError("unregistered replication")
        start = REPLICATIONS[replication]
    return {
        "mode": mode,
        "replication": replication,
        "steps": steps,
        "batch": batch,
        "count": count,
        "device": device,
        "seeds": {
            key: start + i for i, key in enumerate(("init", "train", "test", "noise", "draws"))
        },
        "lr": 0.003,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "parameters": 6376,
        "bank_bytes": 2048,
        "workspace_bytes_per_query": 128,
        "arms": list(ARMS),
    }


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources():
    root = Path(__file__).resolve().parents[1]
    return {name: sha(root / name) for name in SOURCES}


def pin():
    return hashlib.sha256(json.dumps(sources(), sort_keys=True).encode()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def generate_pair(plan):
    s = plan["seeds"]
    train = generate(s["train"], plan["steps"] * plan["batch"])
    test = generate(s["test"], plan["count"])
    audit_splits(train, test)
    return train, test


def fingerprint(data):
    h = hashlib.sha256()
    for name, value in sorted(data.items()):
        h.update(json.dumps((name, value.shape, value.dtype.str)).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def state(model):
    return {k: x.detach().cpu().numpy().copy() for k, x in model.state_dict().items()}


def restore(path, device):
    model = Reader()
    weights = {k: torch.from_numpy(a) for k, a in load(path).items()}
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval().requires_grad_(False)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def progress(out, start, phase, **fields):
    record = dict(phase=phase, seconds=perf_counter() - start, **fields)
    line = json.dumps(record, allow_nan=False)
    with (out / "progress.jsonl").open("a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def parity(model, device):
    """Fixed fixture. Check M0 reduction and gradients against a chronological fold."""
    order = torch.arange(24, device=device).flip(0).view(1, -1)
    values = (order * 5 + 3) % 8
    params = (model.symbol, model.address_map, model.value)
    fast = model.store(order, values)
    ref = torch.zeros_like(fast)
    for k, v in zip(order.unbind(1), values.unbind(1), strict=True):
        key = model.address(model.symbol[k % 8], k // 8)
        ref = ref + key[:, :, None] * (model.value[v].tanh() / 4)[:, None, :]
    torch.testing.assert_close(fast, ref, rtol=2e-5, atol=2e-6)
    grads = [torch.autograd.grad(x.square().sum(), params) for x in (ref, fast)]
    for a, b in zip(*grads, strict=True):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-5)


def fit(model, train, plan, arm, out, start):
    device = plan["device"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=plan["lr"],
        weight_decay=plan["weight_decay"],
        betas=(0.9, 0.999),
        eps=1e-8,
        foreach=False,
        fused=False,
    )
    x = tensors({k: train[k] for k in ("order", "values", "prompts", "slots", "second")}, device)
    gold = torch.as_tensor(labels(train)["targets"], device=device)
    batch = plan["batch"]
    model.train()
    sync(device)
    begin = perf_counter()
    losses = []
    norms = []
    for i in range(plan["steps"]):
        s = slice(i * batch, (i + 1) * batch)
        optimizer.zero_grad(set_to_none=True)
        memory = model.store(x["order"][s], x["values"][s])
        logits = model(memory, x["prompts"][s], x["slots"][s], x["second"][s], cut=arm == "B0-cut")
        loss = F.cross_entropy(logits.flatten(0, 1), gold[s].flatten())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), plan["grad_clip"], foreach=False)
        losses.append(loss.detach())
        norms.append(norm.detach())
        optimizer.step()
        if (i + 1) % 128 == 0 or i + 1 == plan["steps"]:
            progress(out, start, "fit", arm=arm, step=i + 1, loss=loss.item())
    sync(device)
    elapsed = perf_counter() - begin
    trace = torch.stack([torch.stack(losses), torch.stack(norms)]).cpu().numpy()
    weights = state(model)
    if not np.isfinite(trace).all() or not all(np.isfinite(a).all() for a in weights.values()):
        raise ValueError("nonfinite training")
    np.savez(out / f"{arm}-training.npz", loss=trace[0], grad_norm=trace[1])
    path = out / f"{arm}-weights.npz"
    np.savez(path, **weights)
    if fingerprint(state(restore(path, device))) != fingerprint(weights):
        raise ValueError("checkpoint round trip")
    return {
        "fit_s": elapsed,
        "step_ms": elapsed * 1000 / plan["steps"],
        "final_loss": float(trace[0, -1]),
        "checkpoint": fingerprint(weights),
    }


def artifacts():
    return {"plan.json", "progress.jsonl", "banks.npz", "fits.json", "scores.json"} | {
        f"{arm}-{kind}.npz" for arm in ARMS for kind in ("initial", "training", "weights", "replay")
    }


def disk_scores(out, plan):
    banks = load(out / "banks.npz")
    arrays = {name: load(out / f"{name}-replay.npz") for name in ARMS}
    fits = json.loads((out / "fits.json").read_text())
    manifest = json.loads((out / "plan.json").read_text())
    if fingerprint(banks) != manifest["test"]:
        raise ValueError("evaluation banks changed")
    for arm, a in arrays.items():
        if fingerprint({"snapshot": a["snapshot"]}) != fits[arm]["snapshot"]:
            raise ValueError("snapshot drift")
    result = recount(banks, arrays, plan["seeds"]["draws"])
    if plan["mode"] != "screen":
        result["verdict"] = "diagnostic_only"
    return result


def compare_scores(a, b):
    # Allow last-bit differences in cross-host NLL, cosine and spectral summaries.
    # Booleans, denominators, gates, names and the file seals must match exactly.
    if type(a) is not type(b):
        raise ValueError("score type mismatch")
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("score fields mismatch")
        for key in a:
            compare_scores(a[key], b[key])
    elif isinstance(a, float):
        if not np.isclose(a, b, rtol=1e-10, atol=1e-12):
            raise ValueError("score mismatch")
    elif a != b:
        raise ValueError("recount mismatch")


def verify(out, expected, *, replication=None):
    """Require an out-of-band report digest. Reconstruct the streams and all scores on CPU."""
    path = out / "report.json"
    if sha(path) != expected or (out / "interrupted.json").exists():
        raise ValueError("unsealed or interrupted report")
    report = json.loads(path.read_text())
    if set(report["files"]) != artifacts() or any(
        sha(out / name) != digest for name, digest in report["files"].items()
    ):
        raise ValueError("sealed file mismatch")
    manifest = json.loads((out / "plan.json").read_text())
    plan = protocol(manifest["protocol"]["mode"], report["replication"])
    if replication is not None and plan["replication"] != replication:
        raise ValueError("unexpected replication")
    if (
        plan != manifest["protocol"]
        or sources() != manifest["sources"]
        or report["mode"] != plan["mode"]
    ):
        raise ValueError("plan drift")
    train, test = generate_pair(plan)
    if (
        fingerprint(train) != manifest["train"]
        or fingerprint(test) != manifest["test"]
        or fingerprint(load(out / "banks.npz")) != manifest["test"]
    ):
        raise ValueError("bank mismatch")
    fits = json.loads((out / "fits.json").read_text())
    for arm in ARMS:
        # Cross-host seeded draws need not be bit-identical. Check the actual tensors.
        initial = load(out / f"{arm}-initial.npz")
        if fingerprint(initial) != manifest["initial"] or not all(
            np.isfinite(a).all() for a in initial.values()
        ):
            raise ValueError("initial weights differ")
        trace = load(out / f"{arm}-training.npz")
        if set(trace) != {"loss", "grad_norm"} or any(
            a.shape != (plan["steps"],) or not np.isfinite(a).all() for a in trace.values()
        ):
            raise ValueError("training trace")
        if (
            fingerprint(load(out / f"{arm}-weights.npz")) != fits[arm]["checkpoint"]
            or float(trace["loss"][-1]) != fits[arm]["final_loss"]
            or fits[arm]["initial"] != manifest["initial"]
        ):
            raise ValueError("checkpoint mismatch")
    result = disk_scores(out, plan)
    compare_scores(result, json.loads((out / "scores.json").read_text()))
    if report["verdict"] != result["verdict"]:
        raise ValueError("recount mismatch")
    return report


def run(out, mode, expected_source, *, replication=None):
    plan = protocol(mode, replication)
    device = plan["device"]
    if pin() != expected_source:
        raise ValueError("source mismatch")
    if out.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("choose a fresh output directory outside the source tree")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = perf_counter()
    try:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        progress(
            out, start, "preflight", mode=mode, replication=replication, source=expected_source
        )
        if device == "cuda":
            if os.environ["CUBLAS_WORKSPACE_CONFIG"] not in (":4096:8", ":16:8"):
                raise ValueError("deterministic cuBLAS workspace required")
            torch.cuda.reset_peak_memory_stats()
        train, test = generate_pair(plan)
        torch.manual_seed(plan["seeds"]["init"])
        initial = state(Reader())
        manifest = {
            "protocol": plan,
            "initial": fingerprint(initial),
            "sources": sources(),
            "train": fingerprint(train),
            "test": fingerprint(test),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "python": platform.python_version(),
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "cuda": torch.version.cuda,
            "workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        }
        write(out / "plan.json", manifest)
        np.savez(out / "banks.npz", **test)
        sealed = {name: sha(out / name) for name in ("plan.json", "banks.npz")}
        fits = {}
        for arm in ARMS:
            model = Reader()
            model.load_state_dict({k: torch.from_numpy(a) for k, a in initial.items()})
            model.to(device)
            parity(model, device)
            name = f"{arm}-initial.npz"
            np.savez(out / name, **state(model))
            sealed[name] = sha(out / name)
            ident = fingerprint(load(out / name))
            if ident != manifest["initial"]:
                raise ValueError("initial weights differ")
            progress(out, start, "start_fit", arm=arm)
            fits[arm] = dict(initial=ident, **fit(model, train, plan, arm, out, start))
            for suffix in ("training", "weights"):
                name = f"{arm}-{suffix}.npz"
                sealed[name] = sha(out / name)
            del model
        if fingerprint(train) != manifest["train"] or fingerprint(test) != manifest["test"]:
            raise ValueError("stream drift")
        # No evaluation until both fixed-step runs and reload checks have completed.
        for arm in ARMS:
            progress(out, start, "evaluate", arm=arm)
            model = restore(out / f"{arm}-weights.npz", device)
            if fingerprint(state(model)) != fits[arm]["checkpoint"]:
                raise ValueError("checkpoint drift")
            sync(device)
            then = perf_counter()
            arrays = replay(model, test, arm == "B0-cut", plan["seeds"]["noise"])
            fits[arm]["replay_s"] = perf_counter() - then
            fits[arm]["snapshot"] = fingerprint({"snapshot": arrays["snapshot"]})
            np.savez(out / f"{arm}-replay.npz", **arrays)
            name = f"{arm}-replay.npz"
            sealed[name] = sha(out / name)
            del model
        write(out / "fits.json", fits)
        sealed["fits.json"] = sha(out / "fits.json")
        result = disk_scores(out, plan)
        write(out / "scores.json", result)
        sealed["scores.json"] = sha(out / "scores.json")
        compare_scores(disk_scores(out, plan), result)
        if pin() != expected_source:
            raise ValueError("source or recount drift")
        progress(out, start, "finish", verdict=result["verdict"])
        files = {name: sha(out / name) for name in sorted(artifacts())}
        report = {
            "files": files,
            "mode": mode,
            "replication": replication,
            "verdict": result["verdict"],
            "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
            "elapsed_s": perf_counter() - start,
        }
        # No successful report on changed inputs, checkpoints or archived logits.
        for name, digest in sealed.items():
            if files[name] != digest:
                raise ValueError(f"artifact drift {name}")
        write(out / "report.json", report)
        return sha(out / "report.json")
    except BaseException as exc:
        write(out / "interrupted.json", {"error": repr(exc), "elapsed_s": perf_counter() - start})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("pin")
    for mode in ("smoke", "probe", "screen", "verify"):
        sub = commands.add_parser(mode)
        sub.add_argument("--out", type=Path, required=True)
        if mode in ("screen", "verify"):
            sub.add_argument("--replication", type=int, choices=tuple(REPLICATIONS))
        if mode == "verify":
            sub.add_argument("--report-sha256", required=True)
        else:
            sub.add_argument("--source-sha256", required=True)
    args = parser.parse_args()
    if args.action == "pin":
        print(pin())
    elif args.action == "verify":
        report = verify(args.out, args.report_sha256, replication=args.replication)
        print("verified", report["verdict"])
    else:
        digest = run(
            args.out,
            args.action,
            args.source_sha256,
            replication=getattr(args, "replication", None),
        )
        print("report_sha256", digest, flush=True)


if __name__ == "__main__":
    main()
