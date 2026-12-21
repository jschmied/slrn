"""Bounded development stages. Only the screen can persist trained projections."""

import json

import torch
from safetensors.torch import load_file, save_file

from ..addressing.polarity import ARMS
from ..bench import require
from ..s1_data import BATCH
from ..s1_metrics import binding_nll
from ..selection.probes import oracle
from ..stage0 import save, sha
from .fit import predict, train, verify_bridge
from .metrics import FINAL, contrast, report
from .model import Bridge, encode, geometry, memory, replay, reword


def frozen(model, heads, probes):
    def leaves(d):
        for v in d.values():
            if isinstance(v, dict):
                yield from leaves(v)
            else:
                yield v

    modules = [model, *heads.values()]
    tensors = [p for m in modules for p in m.parameters()] + list(leaves(probes))
    require(
        all(not m.training for m in modules)
        and all(not p.requires_grad and p.grad is None for p in tensors),
        "unfrozen component",
    )
    return [p._version for p in tensors]


def projected(rates):
    positions = {"lower": 2347927, "train": 1096455, "evaluate": 2760744}
    return sum(n / rates[k] for k, n in positions.items())


def measure_probe(model, bridge, probe, cases, signal, values, path, log, arm):
    checks = verify_bridge(model, bridge, probe, signal, cases, values)
    with path.open("x") as stream:
        n, seconds = log.measure(
            "disposable",
            train,
            model,
            bridge,
            probe,
            signal,
            cases,
            values,
            stream,
            None,
            log,
            arm,
            head=arm,
        )
    _, elapsed = log.measure(
        "probe_eval",
        predict,
        model,
        probe,
        cases,
        values,
        bridge,
        {"original": signal},
        ("original",),
        head=arm,
    )
    positions = sum(len(s) for c in cases for s in c.row.suffixes)
    return {
        "checks": checks,
        "disposable_steps": n,
        "train_rate": positions / seconds,
        "evaluate_rate": positions / elapsed,
    }


def load_projection(root, arm, bridge):
    data = load_file(root / f"{arm}.safetensors", device="cpu")
    w = data["weight"]
    require(
        set(data) == {"weight"}
        and w.shape == bridge.weight.shape
        and w.dtype == torch.float32
        and torch.isfinite(w).all().item(),
        "invalid projection",
    )
    bridge.load_state_dict(data, strict=True)
    return bridge.eval().requires_grad_(False)


def generate(
    mode, model, heads, probes, old, sets, writers, values, out, log, previous=None, root=None
):
    start = frozen(model, heads, probes)
    address = probes["address"]
    dev = sets["dev"]
    ids = values.tolist()
    banks = {}
    stages = {
        "preflight": ["calibration", "probe", "dev"],
        "screen": ["calibration", "train", "dev"],
        "word-order": ["dev"],
    }[mode]
    for k in stages:
        banks[k], secs = log.measure(
            "cache", encode, model, address, sets[k], writers[k], k == "dev", log, split=k
        )
    positions = sum(len(c.row.original) * 3 + sum(map(len, c.row.suffixes)) for c in dev)
    positions += sum(len(s) for w in writers["dev"] for s in w.sequences)
    rates = {"lower": positions / secs}
    exact = banks["dev"]
    actual = exact
    cases = dev
    if mode == "word-order":
        cases = sets["alternate"]
        actual, _ = log.measure("alternate", reword, model, exact, cases, address)
    result = {
        "arms": {},
        "cache_bytes": {k: v.nbytes() for k, v in banks.items()},
        "updates": 0,
        "geometry": geometry(actual, cases),
        "questions": len(dev) * 8,
        "changed": sum(
            a != b for c in dev for a, b in zip(c.row.targets, c.targets("wrong"), strict=True)
        ),
    }
    if mode != "preflight":
        off, _ = log.measure("off", predict, model, actual, cases, values)
        save(out / "off.json", off["off"])
    for arm in ARMS:
        head = heads[arm]
        probe = probes[arm]
        mean = probe["v_mean"]
        bridge = Bridge(model)
        reads, errors = memory(exact, head, mean)
        drift = replay(dev, arm, reads, probe, old)
        log.event("anchor", "verified", arm=arm, drift=drift)
        info = {"anchor_drift": drift, "errors": errors}
        result["arms"][arm] = info
        if mode == "word-order":
            reads, info["alternate_errors"] = memory(actual, head, mean)
            info["calibration"] = previous["arms"][arm]["calibration"]
            bridge.scale = info["calibration"]["scale"]
            load_projection(root, arm, bridge)
        else:
            cal = banks["calibration"]
            info["calibration"] = bridge.calibrate(
                cal.questions, memory(cal, head, mean)[0]["original"]
            )
            split = "train" if mode == "screen" else "probe"
            fit = banks[split]
            signal = memory(fit, head, mean)[0]["original"]
            path = out / f"{arm}.jsonl"
            if mode == "preflight":
                info.update(
                    measure_probe(model, bridge, fit, sets[split], signal, values, path, log, arm)
                )
                continue
            require(
                info["calibration"] == previous["arms"][arm]["calibration"], "calibration drift"
            )
            base, _ = log.measure(
                "initial",
                predict,
                model,
                actual,
                cases,
                values,
                bridge,
                reads,
                ("original",),
                arm=arm,
            )
            save(out / f"{arm}-initial.json", base)

            def midpoint(bridge=bridge, reads=reads, arm=arm, info=info):
                mid, _ = log.measure(
                    "midpoint",
                    predict,
                    model,
                    actual,
                    cases,
                    values,
                    bridge,
                    reads,
                    FINAL[:3],
                    arm=arm,
                )
                save(out / f"{arm}-mid.json", mid)
                info["midpoint"] = binding_nll(cases, mid)

            with path.open("x") as stream:
                n, _ = log.measure(
                    "training",
                    train,
                    model,
                    bridge,
                    fit,
                    signal,
                    sets[split],
                    values,
                    stream,
                    midpoint,
                    log,
                    arm,
                    head=arm,
                )
            info["steps"] = n
            result["updates"] += n
            bridge.eval().requires_grad_(False)
            save_file(bridge.state_dict(), out / f"{arm}.safetensors")
        info["zero_verified"] = verify_zero(
            model, bridge, actual, reads["zero"], cases, values, off
        )
        final, _ = log.measure(
            "final", predict, model, actual, cases, values, bridge, reads, FINAL, arm=arm
        )
        path = out / f"{arm}-final.json"
        save(path, final)
        rows = {**off, **json.loads(path.read_text())}
        info.update(report(cases, rows, ids))
        if mode == "word-order":
            original = json.loads((root / f"{arm}-final.json").read_text())["original"]
            info["vs_exact"] = contrast(cases, original, rows["original"], ids)
            info["exact_passed"] = previous["arms"][arm]["passed"]
        else:
            info["vs_initial"] = contrast(cases, base["original"], rows["original"], ids)
    if mode == "preflight":
        for k in ("train", "evaluate"):
            rates[k] = min(a[k + "_rate"] for a in result["arms"].values())
        result.update(
            rates=rates, projected_seconds=projected(rates), decision="stop_for_repricing"
        )
    else:
        passed = [a for a in ARMS if result["arms"][a]["passed"]]
        result.update(
            passes=passed,
            decision="word_order_eligible" if mode == "screen" and passed else "stop_for_review",
        )
        save(out / "gates.json", result)
        log.event("gates", "sealed", sha256=sha(out / "gates.json"))
        if mode == "screen":
            for arm in ARMS:
                info = result["arms"][arm]
                bridge = load_projection(out, arm, Bridge(model))
                bridge.scale = info["calibration"]["scale"]
                info["privileged"], _ = log.measure(
                    "privileged",
                    privileged,
                    model,
                    heads[arm],
                    probes[arm]["v_mean"],
                    bridge,
                    exact,
                    dev,
                    values,
                    out,
                    arm,
                    head=arm,
                )
    require(frozen(model, heads, probes) == start, "frozen tensors changed")
    result.update(
        frozen=True,
        controls_checked=True,
        stable_reproduced=True,
        files={
            f.name: sha(f)
            for f in out.iterdir()
            if f.is_file() and f.name not in {"progress.jsonl", "worker-stack.log", "plan.json"}
        },
    )
    return result


def verify_zero(model, bridge, bank, zero, cases, values, off):
    from ..s1_metrics import records
    from .model import forward

    q = bank.questions[0]
    with torch.no_grad():
        score = forward(model, q, bridge, zero[:BATCH])
        require(
            records(score, cases[:BATCH], values, "off") == off["off"][:BATCH], "zero state drift"
        )
    return True


@torch.no_grad()
def privileged(model, head, mean, bridge, bank, cases, values, out, arm):
    # This function is called only after every head's model predictions and gates are on disk.
    require((out / "gates.json").is_file(), "gates not sealed")
    slots = torch.tensor([c.history.queries for c in cases], device=values.device)
    signal = oracle(head.value(bank.values["original"].float()) - mean, slots)
    rows = predict(model, bank, cases, values, bridge, {"original": signal}, ("original",))[
        "original"
    ]
    save(out / f"{arm}-privileged.json", rows)
    original = json.loads((out / f"{arm}-final.json").read_text())["original"]
    return contrast(cases, original, rows, values.tolist())
