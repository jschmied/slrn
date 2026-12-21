"""Privileged direct training. Keep the two evaluation paths separate."""

import json
import math

import numpy as np
import torch
from safetensors.torch import save_file

from ..addressing.inputs import indices
from ..addressing.polarity import ARMS
from ..bench import require
from ..lm_ranks.capture import collect, store
from ..lm_ranks.experiment import check_rows
from ..lm_read.experiment import frozen, load_projection, verify_zero
from ..lm_read.fit import train, verify_bridge
from ..lm_read.metrics import FINAL
from ..lm_read.model import Bridge, encode, memory, replay
from ..selection.probes import oracle, swap
from ..stage0 import sha
from .metrics import summarize


@torch.no_grad()
def direct_reads(bank, head, mean, slots):
    """The recipient supplies slots even when the value bank comes from its donor."""
    reads = {}
    for side, v in bank.values.items():
        require(
            slots.shape == (len(v), 8) and ((slots >= 0) & (slots < v.size(1))).all().item(),
            "invalid privileged slots",
        )
        rows = head.value(v.float()) - mean
        reads[side] = oracle(rows, slots)
        if side == "original" and len(bank.values) > 1:
            reads["shuffle"] = oracle(swap(rows), slots)
    require(all(torch.isfinite(v).all().item() for v in reads.values()), "bad direct signal")
    return reads


@torch.no_grad()
def ratios(bridge, questions, reads):
    norm = torch.cat([q.delimiters() for q in questions]).float().norm()
    result = {k: (bridge.delta(x).norm() / norm).item() for k, x in reads.items()}
    require(all(math.isfinite(x) and x > 0 for x in result.values()), "invalid injection ratio")
    return result


def load_prior(root):
    with (
        np.load(root / "model.npz", allow_pickle=False) as m,
        np.load(root / "direct.npz", allow_pickle=False) as d,
    ):
        return dict(m) | dict(d)


def match(data, prior, source, target):
    for field in ("logits", "rank", "top", "log_z", "rival", "ties"):
        x, y = data[source + "/" + field], prior[target + "/" + field]
        require(x.dtype == y.dtype and np.array_equal(x, y), f"rank replay drift {target}/{field}")


def generate(model, heads, probes, old, sets, writers, values, out, log, previous, root, ranks):
    prior = load_prior(ranks)
    dev = sets["dev"]
    meta = indices(dev)
    meta.update(
        edited=np.array([c.targets("edited") for c in dev]),
        change=np.array([c.row.change for c in dev]),
        values=values.cpu().numpy(),
    )
    for k, v in meta.items():
        require(np.array_equal(v, prior[k]), f"index drift {k}")
    baselines = {}
    for a in ARMS:
        b = load_projection(root, a, Bridge(model))
        b.scale = previous["arms"][a]["calibration"]["scale"]
        baselines[a] = b
    modules = {**heads, **{a + "_old": b for a, b in baselines.items()}}
    start = frozen(model, modules, probes)
    banks = {}
    slots = {}
    for k in ("calibration", "train", "dev"):
        slots[k] = torch.tensor([c.history.queries for c in sets[k]], device=values.device)
        banks[k], _ = log.measure(
            "cache", encode, model, probes["address"], sets[k], writers[k], k == "dev", log, split=k
        )
    cal, fit, bank = (banks[k] for k in ("calibration", "train", "dev"))
    passes = 0

    def capture(dest, key, side, bridge=None, signal=None, arm=None):
        nonlocal passes
        (rows, arrays), _ = log.measure(
            "predict",
            collect,
            model,
            bank,
            dev,
            values,
            side,
            bridge,
            signal,
            condition=key,
            arm=arm,
        )
        dest.update({key + "/" + k: x for k, x in arrays.items()})
        passes += 1
        return rows

    off = capture(meta, "off", "off")
    check_rows(off, json.loads((root / "off.json").read_text()))
    match(meta, prior, "off", "off")
    meta = store(out / "shared.npz", meta)
    files = ["shared.npz"]
    # Reproduce all three old oracle passes before the first optimizer step.
    direct = {}
    for arm in ARMS:
        direct[arm] = direct_reads(bank, heads[arm], probes[arm]["v_mean"], slots["dev"])
        buf = {}
        rows = capture(buf, "replay", "original", baselines[arm], direct[arm]["original"], arm)
        check_rows(rows, json.loads((root / f"{arm}-privileged.json").read_text()))
        match(buf, prior, "replay", arm + "/privileged")
    log.event(
        "baseline", "verified", ranks=sha(ranks / "direct.npz"), shared=sha(out / "shared.npz")
    )

    def run(arm):
        head, probe = heads[arm], probes[arm]
        mean = probe["v_mean"]
        ridge, errors = memory(bank, head, mean)
        drift = replay(dev, arm, ridge, probe, old)
        ref = previous["arms"][arm]
        require(errors == ref["errors"] and drift == ref["anchor_drift"], "ridge anchor drift")
        bridge = Bridge(model)
        signals = {
            "ridge": memory(cal, head, mean)[0]["original"],
            "direct": direct_reads(cal, head, mean, slots["calibration"])["original"],
        }
        calibration = bridge.calibrate(cal.questions, signals["ridge"])
        require(calibration == ref["calibration"], "scale drift")
        before = ratios(bridge, cal.questions, signals)
        signal = direct_reads(fit, head, mean, slots["train"])["original"]
        checks = verify_bridge(model, bridge, fit, signal, sets["train"], values)
        data = {"index": meta["index"]}
        capture(data, "initial", "original", bridge, direct[arm]["original"], arm)

        def midpoint():
            for side in FINAL[:3]:
                capture(data, "midpoint/" + side, side, bridge, direct[arm][side], arm)

        with (out / f"{arm}.jsonl").open("x") as stream:
            steps, _ = log.measure(
                "training",
                train,
                model,
                bridge,
                fit,
                signal,
                sets["train"],
                values,
                stream,
                midpoint,
                log,
                arm,
                head=arm,
            )
        require(steps == ref["steps"], "training budget drift")
        bridge.eval().requires_grad_(False)
        save_file(bridge.state_dict(), out / f"{arm}.safetensors")
        restored = load_projection(out, arm, Bridge(model))
        restored.scale = bridge.scale
        require(torch.equal(restored.weight, bridge.weight), "projection reload drift")
        zero = verify_zero(model, restored, bank, ridge["zero"], dev, values, {"off": off})
        for path, reads in (("direct", direct[arm]), ("ridge", ridge)):
            for side in FINAL:
                capture(data, path + "/" + side, side, restored, reads[side], arm)
        saved = store(out / f"{arm}.npz", data)
        metrics, _ = log.measure("summarize", summarize, meta | saved, arm, prior, head=arm)
        files.extend(arm + s for s in (".jsonl", ".safetensors", ".npz"))
        return dict(
            steps=steps,
            calibration=calibration,
            initial_ratios=before,
            final_ratios=ratios(restored, cal.questions, signals),
            checks=checks,
            zero_verified=zero,
            anchor_drift=drift,
            errors=errors,
            **metrics,
        )

    arms = {a: run(a) for a in ARMS}
    require(frozen(model, modules, probes) == start, "frozen tensors changed")
    size = sum((out / k).stat().st_size for k in files)
    require(size < 600 * 1024**2, "artifact budget exceeded")
    return {
        "arms": arms,
        "decision": "stop_for_review",
        "diagnostic_only": True,
        "frozen": True,
        "indexed_replay": True,
        "stable_reproduced": True,
        "dev_passes": passes,
        "cache_bytes": {k: v.nbytes() for k, v in banks.items()},
        "updates": sum(x["steps"] for x in arms.values()),
        "train_questions": len(sets["train"]) * 8,
        "calibration_questions": len(sets["calibration"]) * 8,
        "questions": int(meta["y"].size),
        "changed": int((meta["y"] != meta["z"]).sum()),
        "artifact_bytes": size,
        "files": {k: sha(out / k) for k in files},
    }
