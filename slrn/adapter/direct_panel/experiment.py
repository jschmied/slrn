"""Replay the frozen comparator, then evaluate every preregistered fit."""

import math

import numpy as np
import torch

from ..addressing.polarity import ARMS
from ..bench import require
from ..direct_fit.experiment import match
from ..lm_ranks.capture import store
from ..lm_read.experiment import frozen, load_projection
from ..lm_read.model import Bridge
from ..s1_data import BATCH
from ..stage0 import sha
from .capture import collect, encode, metadata
from .fit import fit
from .metrics import summarize
from .protocol import GRID
from .sites import PanelBridge, diagnostics, prefixes


def peaks(device):
    if device.type == "cuda":
        return {
            "allocated": torch.cuda.max_memory_allocated(device),
            "reserved": torch.cuda.max_memory_reserved(device),
        }
    return {"allocated": 0, "reserved": 0}


def generate(model, heads, probes, sets, values, out, log, previous, root):
    start = frozen(model, heads, probes)
    files = []
    passes = {"tiny": 0, "dev": 0}
    samples = {**sets, "tiny": sets["train"][:BATCH]}
    banks = {}
    for split in ("calibration", "train", "dev", "tiny"):
        banks[split], _ = log.measure(
            "cache", encode, model, samples[split], split in ("dev", "tiny"), log, split=split
        )
    cal, train, dev, small = (banks[k] for k in ("calibration", "train", "dev", "tiny"))
    require(
        torch.equal(train.values["original"][:BATCH], small.values["original"])
        and torch.equal(train.questions[0].hidden, small.questions[0].hidden),
        "sample drift",
    )

    def capture(split, name, key, questions, site="M", bridge=None, signal=None):
        data, _ = log.measure(
            "score",
            collect,
            model,
            questions,
            site,
            bridge,
            signal,
            values,
            samples[split],
            key,
            split=split,
            fit=name,
            condition=key,
        )
        passes[split] += 1
        return data

    def archive(name, arrays):
        files.append(name + ".npz")
        return store(out / files[-1], arrays)

    shared = {}
    for split in ("dev", "tiny"):
        meta = metadata(samples[split], values)
        meta.update(capture(split, "shared", "off", banks[split].questions))
        shared[split] = archive(split, meta)
    with np.load(root / "shared.npz", allow_pickle=False) as expected:
        for k, v in shared["dev"].items():
            require(np.array_equal(v, expected[k]), "dev index or off drift")

    cal_sites = prefixes(model, cal.questions)
    tiny_sites = prefixes(model, small.questions)
    cal_hidden = {k: torch.cat([q.delimiters() for q in qs]) for k, qs in cal_sites.items()}
    cal_v, dev_reads, old = {}, {}, {}
    for arm in ARMS:
        head, mean = heads[arm], probes[arm]["v_mean"]
        ref = previous["arms"][arm]
        cal_v[arm] = cal.signals(head, mean)["original"]
        dev_reads[arm] = dev.signals(head, mean)
        init = PanelBridge(model, "linear")
        init.scale = ref["calibration"]["scale"]
        ratio = diagnostics(init, cal_hidden["M"], cal_v[arm])["ratio"]
        require(math.isclose(ratio, ref["initial_ratios"]["direct"], rel_tol=1e-5), "scale drift")
        b = load_projection(root, arm, Bridge(model))
        b.scale = init.scale
        old[arm] = capture("dev", arm, "old118", dev.questions, "M", b, dev_reads[arm]["original"])
        with np.load(root / f"{arm}.npz", allow_pickle=False) as expected:
            require(
                np.array_equal(shared["dev"]["index"], expected["index"]), "baseline index drift"
            )
            match(old[arm], expected, "old118", "direct/original")
    log.event("baseline", "verified", dev=sha(out / "dev.npz"), tiny=sha(out / "tiny.npz"))
    small_reads = small.signals(heads["GADD"], probes["GADD"]["v_mean"])
    initialized = {}
    setup_peak = peaks(model.device)

    def run(name, arm, site, kind, tiny):
        split = "tiny" if tiny else "dev"
        reads = small_reads if tiny else dev_reads[arm]
        train_q = tiny_sites[site] if tiny else train.questions
        eval_q = train_q if tiny else dev.questions
        signal = (
            reads["original"]
            if tiny
            else train.signals(heads[arm], probes[arm]["v_mean"])["original"]
        )
        data = {"index": shared[split]["index"]}
        if not tiny:
            data.update(old[arm])

        def evaluate(bridge, key):
            v = reads[key] if key in reads else reads["original"]
            data.update(capture(split, name, key, eval_q, site, bridge, v))
            if key == "0":
                if kind == "linear":
                    initialized[site] = {k: x for k, x in data.items() if k.startswith("0/")}
                if kind in ("factor", "silu"):
                    match(data, initialized[site], "0", "0")

        if model.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(model.device)
        info, elapsed = log.measure(
            "fit",
            fit,
            model,
            values,
            site,
            kind,
            previous["arms"][arm],
            cal_hidden[site],
            cal_v[arm],
            train_q,
            signal,
            samples["tiny" if tiny else "train"],
            tiny,
            name,
            out,
            log,
            evaluate,
            cell=name,
        )
        files.extend([name + ".jsonl", name + ".safetensors"])
        saved = archive(name, data)
        summary, _ = log.measure("recount", summarize, shared[split], saved, tiny, cell=name)
        info.update(arm=arm, seconds=elapsed, peak_bytes=peaks(model.device), **summary)
        require(frozen(model, heads, probes) == start, "frozen tensor drift")
        return info

    fits = {}
    for site, kind in GRID:
        name = f"{site}-{kind}"
        fits[name] = run(name, "GADD", site, kind, True)
    for arm in ARMS:
        fits[arm] = run(arm, arm, "M", "linear", False)
    size = sum((out / k).stat().st_size for k in files)
    require(len(set(files)) == 47 and size < 600 * 1024**2, "artifact count or size")
    all_peaks = [setup_peak, *(t["peak_bytes"] for t in fits.values())]
    meta = shared["dev"]
    return {
        "decision": "stop_for_review",
        "diagnostic_only": True,
        "frozen": True,
        "baseline_verified": True,
        "fits": fits,
        "files": {k: sha(out / k) for k in files},
        "artifact_bytes": size,
        "updates": sum(t["steps"] for t in fits.values()),
        "tiny_passes": passes["tiny"],
        "dev_passes": passes["dev"],
        "questions": int(meta["y"].size),
        "tiny_questions": int(shared["tiny"]["y"].size),
        "changed": int((meta["y"] != meta["z"]).sum()),
        "calibration_questions": len(samples["calibration"]) * 8,
        "train_questions": len(samples["train"]) * 8,
        "cache_bytes": {k: v.nbytes() for k, v in banks.items()},
        "peak_allocated": max(x["allocated"] for x in all_peaks),
        "peak_reserved": max(x["reserved"] for x in all_peaks),
    }
